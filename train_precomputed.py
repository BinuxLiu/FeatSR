import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import argparse
import os
from pathlib import Path
from tqdm import tqdm
from datetime import datetime
from typing import Dict, Tuple, Optional, Union
import torch.nn.functional as F
import gc
import psutil
import GPUtil

from utils.data_gen_offline import create_dataloaders, precompute_and_save_features, precompute_for_predefined_splits
from utils.gram_loss import GramLoss
from model.sf_model import UpSampler_Model
from model.lift import LiFT


class SuperFeatTrainer:
    """Trainer for SuperFeat models"""
    
    def __init__(
        self,
        upsampler: Union[UpSampler_Model, LiFT],
        train_loader: DataLoader,
        val_loader: DataLoader,
        device: str = "cuda",
        learning_rate: float = 1e-4,
        checkpoint_dir: str = "./checkpoints",
        log_dir: str = "./logs",
        lambda_l2: float = 1.0,
        lambda_cos: float = 1.0,
        lambda_gram: float = 1.0,
        exp_name: str = "upsampler"
    ):
        self.device = device
        self.upsampler = upsampler.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.exp_name = exp_name

        self.lambda_l2 = lambda_l2
        self.lambda_cos = lambda_cos
        self.lambda_gram = lambda_gram

        self.optimizer_up = optim.AdamW(
            self.upsampler.parameters(),
            lr=learning_rate
        )

        # Learning rate schedulers
        self.scheduler_up = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer_up, T_max=100, eta_min=1e-6
        )

        # Loss function
        self.criterion_l2 = nn.MSELoss()
        self.criterion_cos = nn.CosineEmbeddingLoss()
        self.gram_loss = GramLoss(
            mode='spatial',
            pool_hw=None,
            center=True,
            l2norm=True,
            remove_neg=False,
        )

        # Setup directories
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(exist_ok=True, parents=True)

        # Tensorboard writer
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.writer = SummaryWriter(f"/root/tf-logs")
        # superfeat_{timestamp}

        # Training state
        self.epoch = 0
        self.best_val_loss = float('inf')

        # Memory monitoring
        self.memory_stats = {'ram': [], 'gpu': []}

        # DataLoader management for proper cleanup
        self.dataloader_refs = []

    def monitor_memory(self) -> Dict[str, float]:
        """Monitor current memory usage"""
        memory_info = {}

        # RAM usage
        process = psutil.Process()
        ram_usage = process.memory_info().rss / 1024 / 1024  # MB
        memory_info['ram_mb'] = ram_usage

        # GPU usage
        if self.device == 'cuda':
            try:
                gpu = GPUtil.getGPUs()[0]
                memory_info['gpu_mb'] = gpu.memoryUsed
                memory_info['gpu_percent'] = gpu.memoryUtil * 100
            except:
                memory_info['gpu_mb'] = 0
                memory_info['gpu_percent'] = 0

        return memory_info

    def log_memory_usage(self):
        """Log current memory usage"""
        mem_info = self.monitor_memory()
        print(f"Memory - RAM: {mem_info['ram_mb']:.1f}MB", end="")
        if self.device == 'cuda':
            print(f", GPU: {mem_info['gpu_mb']:.1f}MB ({mem_info['gpu_percent']:.1f}%)")
        else:
            print()

        # Store for tracking
        self.memory_stats['ram'].append(mem_info['ram_mb'])
        if self.device == 'cuda':
            self.memory_stats['gpu'].append(mem_info['gpu_mb'])

        # Check memory thresholds
        ram_threshold = 80  # 80% of system RAM
        gpu_threshold = 90  # 90% of GPU memory

        if mem_info['ram_mb'] > psutil.virtual_memory().total * ram_threshold / 100 / 1024 / 1024:
            print(f"Warning: High RAM usage ({mem_info['ram_mb']:.1f}MB). Consider reducing batch_size or num_workers.")

        if self.device == 'cuda' and 'gpu_percent' in mem_info:
            if mem_info['gpu_percent'] > gpu_threshold:
                print(f"Warning: High GPU memory usage ({mem_info['gpu_percent']:.1f}%). Consider reducing batch_size.")

    def cleanup_dataloaders(self):
        """Properly cleanup DataLoader resources"""
        try:
            # Force garbage collection to clean up DataLoader workers
            if hasattr(self, 'train_loader') and self.train_loader is not None:
                # Shutdown the iterator to clean up workers
                try:
                    if hasattr(self.train_loader, '_iterator') and self.train_loader._iterator is not None:
                        self.train_loader._iterator._shutdown_workers()
                except (AttributeError, RuntimeError):
                    pass
                self.train_loader = None

            if hasattr(self, 'val_loader') and self.val_loader is not None:
                try:
                    if hasattr(self.val_loader, '_iterator') and self.val_loader._iterator is not None:
                        self.val_loader._iterator._shutdown_workers()
                except (AttributeError, RuntimeError):
                    pass
                self.val_loader = None

            # Clear any cached data
            gc.collect()

        except Exception as e:
            print(f"Warning: DataLoader cleanup failed: {e}")

    def __del__(self):
        """Cleanup resources when trainer is deleted"""
        try:
            self.cleanup_dataloaders()
        except Exception:
            pass  # Ignore errors during cleanup

        try:
            if hasattr(self, 'writer') and self.writer is not None:
                self.writer.close()
        except Exception:
            pass  # Ignore errors during cleanup

        try:
            if hasattr(self, 'device') and self.device == 'cuda':
                torch.cuda.empty_cache()
        except Exception:
            pass  # Ignore errors during cleanup
    
    def train_epoch(self) -> Dict[str, float]:
        
        self.upsampler.train()

        total_gram_loss = 0
        total_mse_loss = 0
        total_cos_loss = 0
        total_loss = 0
        num_batches = 0
        lambda_gram = self.lambda_gram
        lambda_l2 = self.lambda_l2
        lambda_cos = self.lambda_cos

        pbar = tqdm(self.train_loader, desc=f"Train Epoch {self.epoch}")
        
        for batch in pbar:
            
            lr_features = batch['lr_features'].to(self.device, non_blocking=True) # [B, 14, 14, 384]
            hr_features = batch['hr_features'].to(self.device, non_blocking=True) # [B, 28, 28, 384]
            lr_image = batch.get('lr_image')
            if lr_image is not None:
                lr_image = lr_image.to(self.device, non_blocking=True) # [B, 3, 224, 224]

            self.optimizer_up.zero_grad()
            
            lr_features_upsampled = self.upsampler(lr_image, lr_features) # [B, 28, 28, 384]
            
            if lambda_gram > 0:
                gram_loss = lambda_gram * self.gram_loss(
                    teacher=hr_features, 
                    student=lr_features_upsampled
                )
            else:
                gram_loss = torch.tensor(0.0, device=self.device)
            
            if lambda_l2 > 0:
                mse_loss = lambda_l2 * self.criterion_l2(lr_features_upsampled, hr_features)
            else:
                mse_loss = torch.tensor(0.0, device=self.device)

            if lambda_cos > 0:  
                hr_embed = hr_features.view(hr_features.size(0), -1)
                lr_upsampled_embed = lr_features_upsampled.view(lr_features_upsampled.size(0), -1)
                cos_loss = lambda_cos * self.criterion_cos(lr_upsampled_embed, hr_embed, target=torch.ones(hr_embed.size(0), device=self.device))
            else:
                cos_loss = torch.tensor(0.0, device=self.device)

            loss = gram_loss + mse_loss + cos_loss
            loss.backward()

            torch.nn.utils.clip_grad_norm_(self.upsampler.parameters(), 1.0)

                # Clear computation graph to prevent memory leaks
            loss.detach_()

            self.optimizer_up.step()

            # Periodic memory cleanup (every 100 batches)
            if num_batches % 100 == 0 and self.device == 'cuda':
                torch.cuda.empty_cache()

            total_gram_loss += gram_loss.item()
            total_mse_loss += mse_loss.item()
            total_cos_loss += cos_loss.item()
            total_loss += loss.item()
            num_batches += 1
            

            pbar.set_postfix({
                'gram': f"{gram_loss.item():.4f}",
                'mse': f"{mse_loss.item():.4f}",
                'cos': f"{cos_loss.item():.4f}",
                'total': f"{loss.item():.4f}",
            })
        

        metrics = {
            'train_gram_loss': total_gram_loss / num_batches,
            'train_mse_loss': total_mse_loss / num_batches,
            'train_cos_loss': total_cos_loss / num_batches,
            'train_total_loss': total_loss / num_batches,
        }
        
        return metrics
    
    def validate(self) -> Dict[str, float]:
        """Validate the models"""
        self.upsampler.eval()

        total_gram_loss = 0
        total_mse_loss = 0
        total_cos_loss = 0
        total_loss = 0
        num_batches = 0
        lambda_gram = self.lambda_gram
        lambda_l2 = self.lambda_l2
        lambda_cos = self.lambda_cos

        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc="Validation")
            
            for batch in pbar:
                
                lr_features = batch['lr_features'].to(self.device, non_blocking=True) # [B, 14, 14, 384]
                hr_features = batch['hr_features'].to(self.device, non_blocking=True) # [B, 28, 28, 384]
                lr_image = batch.get('lr_image')
                if lr_image is not None:
                    lr_image = lr_image.to(self.device, non_blocking=True) # [B, 3, 224, 224]

                
                lr_features_upsampled = self.upsampler(lr_image, lr_features) # [B, 28, 28, 384]
                
                if lambda_gram > 0:
                    gram_loss = lambda_gram * self.gram_loss(
                    teacher=hr_features,
                    student=lr_features_upsampled
                )
                else:
                    gram_loss = torch.tensor(0.0, device=self.device)

                if lambda_l2 > 0:
                    mse_loss = lambda_l2 * self.criterion_l2(lr_features_upsampled, hr_features)
                else:
                    mse_loss = torch.tensor(0.0, device=self.device)

                if lambda_cos > 0:
                    hr_embed = hr_features.view(hr_features.size(0), -1)
                    lr_upsampled_embed = lr_features_upsampled.view(lr_features_upsampled.size(0), -1)
                    cos_loss = lambda_cos * self.criterion_cos(lr_upsampled_embed, hr_embed, target=torch.ones(hr_embed.size(0), device=self.device))
                else:
                    cos_loss = torch.tensor(0.0, device=self.device)

                loss = gram_loss + mse_loss + cos_loss
                
                total_gram_loss += gram_loss.item()
                total_mse_loss += mse_loss.item()
                total_cos_loss += cos_loss.item()
                total_loss += loss.item()
                num_batches += 1
                
                pbar.set_postfix({
                    'val_gram': f"{gram_loss.item():.4f}",
                    'val_mse': f"{mse_loss.item():.4f}",
                    'val_cos': f"{cos_loss.item():.4f}",
                    'val_total': f"{loss.item():.4f}"
                })
        
        metrics = {
            'val_gram_loss': total_gram_loss / num_batches,
            'val_mse_loss': total_mse_loss / num_batches,
            'val_cos_loss': total_cos_loss / num_batches,
            'val_total_loss': total_loss / num_batches,
        }
        
        return metrics
    
    def save_checkpoint(self, filename: Optional[str] = None, is_best: bool = False):
        """Save model checkpoint"""
        
        checkpoint = {
            'epoch': self.epoch,
            'upsampler_state_dict': self.upsampler.state_dict(),
            'optimizer_up_state_dict': self.optimizer_up.state_dict(),
            'scheduler_up_state_dict': self.scheduler_up.state_dict(),
            'best_val_loss': self.best_val_loss,
        }
        
        if is_best:
            best_path = self.checkpoint_dir / f"upsampler_best_model_{self.exp_name}.pth"
            torch.save(checkpoint, best_path)
            print(f"Saved best model to {best_path}")
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load model checkpoint"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.epoch = checkpoint['epoch']
        self.upsampler.load_state_dict(checkpoint['upsampler_state_dict'])
        self.optimizer_up.load_state_dict(checkpoint['optimizer_up_state_dict'])
        self.scheduler_up.load_state_dict(checkpoint['scheduler_up_state_dict'])
        self.best_val_loss = checkpoint['best_val_loss']
        
        print(f"Loaded checkpoint from epoch {self.epoch}")
    
    def train(self, num_epochs: int, save_frequency: int = 5):
        """Main training loop"""
        print(f"\nStarting training for {num_epochs} epochs")
        print(f"Device: {self.device}")
        print("-" * 50)
        
        # Early stopping parameters
        patience = 3
        patience_counter = 0
        
        for epoch in range(num_epochs):
            self.epoch = epoch + 1
            
            # Log memory usage at start of epoch
            if self.epoch == 1:  # Only log for first epoch to avoid spam
                self.log_memory_usage()

            # Train
            train_metrics = self.train_epoch()

            # Validate
            val_metrics = self.validate()
            
            # Update learning rate
            self.scheduler_up.step()
            
            # Log to tensorboard
            for key, value in train_metrics.items():
                self.writer.add_scalar(f'Train/{key}', value, self.epoch)
            for key, value in val_metrics.items():
                self.writer.add_scalar(f'Val/{key}', value, self.epoch)
            
            # Log learning rates
            self.writer.add_scalar('LR/upsampler', self.optimizer_up.param_groups[0]['lr'], self.epoch)
            
            # Save checkpoint
            is_best = val_metrics['val_total_loss'] < self.best_val_loss
            if not is_best:
                patience_counter += 1
                print(f"  No improvement. Patience: {patience_counter}/{patience}")
                if patience_counter >= patience:
                    print("  Early stopping triggered")
                    break
            if is_best:
                self.best_val_loss = val_metrics['val_total_loss']
                patience_counter = 0  # Reset patience counter when we find a better model
                print(f"  New best validation loss: {self.best_val_loss:.4f}")
            
            if self.epoch % save_frequency == 0 or is_best:
                self.save_checkpoint(is_best=is_best)

        print("\nTraining completed!")

        # Log final memory usage
        print("\nFinal memory usage:")
        self.log_memory_usage()

        # Memory usage summary
        if self.memory_stats['ram']:
            ram_peak = max(self.memory_stats['ram'])
            print(f"Peak RAM usage: {ram_peak:.1f}MB")

        if self.device == 'cuda' and self.memory_stats['gpu']:
            gpu_peak = max(self.memory_stats['gpu'])
            print(f"Peak GPU memory usage: {gpu_peak:.1f}MB")

        self.writer.close()

        # Cleanup DataLoader resources
        self.cleanup_dataloaders()

        # Clear CUDA cache
        if self.device == 'cuda':
            torch.cuda.empty_cache()


def main():
    # Fix CUDA multiprocessing issue - ensure spawn method is used
    import multiprocessing as mp
    try:
        current_method = mp.get_start_method(allow_none=True)
        if current_method != 'spawn':
            mp.set_start_method('spawn', force=True)
            print("Set multiprocessing start method to 'spawn' for CUDA compatibility")
    except Exception as e:
        print(f"Warning: Could not set multiprocessing method: {e}")
    
    parser = argparse.ArgumentParser(description='Train SuperFeat models')
    
    # Data arguments
    parser.add_argument('--exp_name', type=str, default="upsampler")
    parser.add_argument('--image_dir', type=str, required=True,
                        help='Directory containing training images')
    parser.add_argument('--precomputed_index', type=str, default=None,
                        help='Path to precomputed features index.json')
    parser.add_argument('--precompute_dir', type=str, default=None,
                        help='If set, precompute features into this directory and use them')
    parser.add_argument('--precompute_only', action='store_true',
                        help='Only precompute features and exit')
    parser.add_argument('--batch_size', type=int, default=16,
                        help='Batch size for training')
    parser.add_argument('--lr_size', type=int, default=512,
                        help='Size for low-resolution images')
    parser.add_argument('--hr_size', type=int, default=1024,
                        help='Size for high-resolution images')
    
    # Model arguments
    parser.add_argument('--scale_factor', type=int, default=2,
                        help='Upsampling scale factor')
    parser.add_argument('--num_blocks', type=int, default=1,
                        help='Number of conv blocks in upsampler')
    
    # Training arguments
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of training epochs')
    parser.add_argument('--learning_rate', type=float, default=3e-3,
                        help='Learning rate')
    parser.add_argument('--num_workers', type=int, default=8,
                        help='Number of data loading workers (default: 4, reduce if OOM)')
    parser.add_argument('--use_fp16', action='store_true',
                        help='Use FP16 for faster inference')
    
    # Other arguments
    parser.add_argument('--checkpoint_dir', type=str, default='./logs/models/',
                        help='Directory to save checkpoints')
    parser.add_argument('--log_dir', type=str, default='./logs',
                        help='Directory for tensorboard logs')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    parser.add_argument('--max_images', type=int, default=None,
                        help='Maximum number of images to use (for debugging)')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device for training (cuda/cpu)')
    parser.add_argument('--precompute_batch_size', type=int, default=32,
                    help='Batch size for precomputing features')
    parser.add_argument('--lambda_l2', type=float, default=0.0,
                        help='Lambda for L2 loss')
    parser.add_argument('--lambda_cos', type=float, default=0.0,
                        help='Lambda for Cosine Embedding Loss')
    parser.add_argument('--lambda_gram', type=float, default=0.0,
                        help='Lambda for Gram Loss')
    parser.add_argument('--use_predefined_split', action='store_true',
                       help='Use predefined train/val splits in image_dir')
    parser.add_argument('--precomputed_train_index', type=str, default=None,
                       help='Path to precomputed train features index.json')
    parser.add_argument('--precomputed_val_index', type=str, default=None,
                       help='Path to precomputed val features index.json')
    parser.add_argument('--vit_small_model', type=str, default="vitl_lvd",
                       help='ViT small model name')
    parser.add_argument('--vit_large_model', type=str, default="vitl_lvd",
                       help='ViT large model name')
    args = parser.parse_args()
    
    # Check device
    if args.device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        args.device = 'cpu'
    
    # Optionally precompute features
    if args.precompute_dir is not None:
        print(f"Precomputing features to {args.precompute_dir}...")
        precompute_kwargs = {
            'lr_size': args.lr_size,
            'hr_size': args.hr_size,
            'vit_small_model': args.vit_small_model,
            'vit_large_model': args.vit_large_model,
            'device': args.device,
            'max_images': args.max_images,
            'precompute_batch_size': args.precompute_batch_size,
            'num_workers': args.num_workers
        }
        if args.use_predefined_split:
            indices = precompute_for_predefined_splits(
                image_dir=args.image_dir,
                output_dir=args.precompute_dir,
                **precompute_kwargs
            )
            args.precomputed_train_index = indices['train']
            args.precomputed_val_index = indices['val']
            print(f"Precomputed train index: {args.precomputed_train_index}")
            print(f"Precomputed val index: {args.precomputed_val_index}")
        else:
            index_path = precompute_and_save_features(
                image_dir=args.image_dir,
                output_dir=args.precompute_dir,
                lr_size=args.lr_size,
                hr_size=args.hr_size,
                vit_small_model=args.vit_small_model,
                vit_large_model=args.vit_large_model,
                device=args.device,
                max_images=args.max_images,
                precompute_batch_size=args.precompute_batch_size
            )
            print(f"Precomputed index: {index_path}")
            if args.precompute_only:
                return
            # Use precomputed index for training
            args.precomputed_index = index_path
        if args.precompute_only:
            return
    
    # Create dataloaders
    print("Creating dataloaders...")
    train_loader, val_loader, data_info = create_dataloaders(
        image_dir=args.image_dir,
        batch_size=args.batch_size,
        lr_size=args.lr_size,
        hr_size=args.hr_size,
        vit_small_model=args.vit_small_model,
        vit_large_model=args.vit_large_model,
        num_workers=args.num_workers,
        train_split=0.95,
        device=args.device,
        use_fp16=args.use_fp16,
        max_images=args.max_images,
        precomputed_index=args.precomputed_index,
        precomputed_train_index=args.precomputed_train_index,
        precomputed_val_index=args.precomputed_val_index,
        use_predefined_split=args.use_predefined_split
    )
    
    # Get actual feature dimensions from data
    lr_channels = data_info['feature_shapes']['lr_features'][-1]

    # Create models
    print("\nCreating models...")
    upsampler = UpSampler_Model(
        in_channels=lr_channels,
        scale_factor=args.scale_factor,
        num_blocks=args.num_blocks,
        residual=False,
    )

    upsampler = LiFT(
        in_channels=lr_channels,
        patch_size=16
    )

    # Print model structure
    print(f"\nUpSampler Model Structure:")
    print(upsampler)

    # Print model parameters
    trainable_params = sum(p.numel() for p in upsampler.parameters() if p.requires_grad)
    print(f"UpSampler parameters: {trainable_params / 1e6:.2f}M")

    # Create trainer
    trainer = SuperFeatTrainer(
        upsampler=upsampler,
        train_loader=train_loader,
        val_loader=val_loader,
        device=args.device,
        learning_rate=args.learning_rate,
        checkpoint_dir=args.checkpoint_dir,
        log_dir=args.log_dir,
        lambda_l2=args.lambda_l2,
        lambda_cos=args.lambda_cos,
        lambda_gram=args.lambda_gram,
        exp_name = args.exp_name
    )

    # Monitor initial memory usage
    initial_mem = trainer.monitor_memory()
    print(f"Initial memory - RAM: {initial_mem['ram_mb']:.1f}MB", end="")
    if args.device == 'cuda':
        print(f", GPU: {initial_mem['gpu_mb']:.1f}MB")
    else:
        print()
    
    # Resume from checkpoint if specified
    if args.resume:
        trainer.load_checkpoint(args.resume)
    
    # Train with exception handling
    try:
        trainer.train(num_epochs=args.epochs, save_frequency=5)
    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
        # Save final checkpoint on interrupt
        trainer.save_checkpoint(filename="interrupted_checkpoint.pth")
        # Cleanup resources
        trainer.cleanup_dataloaders()
    except Exception as e:
        print(f"\nTraining failed with error: {e}")
        # Save emergency checkpoint on error
        try:
            trainer.save_checkpoint(filename="emergency_checkpoint.pth")
        except Exception as save_error:
            print(f"Failed to save emergency checkpoint: {save_error}")
        # Cleanup resources before re-raising
        trainer.cleanup_dataloaders()
        raise  # Re-raise the original exception
    else:
        # Normal completion cleanup
        trainer.cleanup_dataloaders()
       
def emergency_cleanup():
    """Emergency cleanup function called on program exit"""
    try:
        # Force CUDA cache cleanup
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

        # Force garbage collection
        gc.collect()

        print("Emergency cleanup completed")

    except Exception as e:
        print(f"Emergency cleanup failed: {e}")


if __name__ == "__main__":
    # Ensure proper cleanup on exit
    import atexit
    atexit.register(emergency_cleanup)

    # Suppress multiprocessing warnings
    # import warnings
    # warnings.filterwarnings("ignore", message="resource_tracker: There appear to be .* leaked semaphore objects")

    # Monkey patch to suppress FileNotFoundError in semaphore cleanup
    try:
        import multiprocessing.synchronize
        original_sem_unlink = multiprocessing.synchronize.sem_unlink

        def safe_sem_unlink(name):
            try:
                return original_sem_unlink(name)
            except FileNotFoundError:
                # Silently ignore FileNotFoundError - semaphore already cleaned up
                pass

        multiprocessing.synchronize.sem_unlink = safe_sem_unlink
    except ImportError:
        pass

    try:
        main()
    except Exception as e:
        print(f"Training failed: {e}")
        emergency_cleanup()
        raise
        
