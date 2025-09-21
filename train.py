import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import argparse
from pathlib import Path
from tqdm import tqdm
from datetime import datetime
from typing import Dict, Union, Optional
import psutil
import GPUtil
import time

from utils.data_gen_online import create_dataloaders, BatchFeatureExtractor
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
        lambda_l2: float = 0.0,
        lambda_cos: float = 0.0,
        lambda_gram: float = 0.0,
        vit_small_model: str = "vits_lvd",
        vit_large_model: str = "vits_lvd",
        use_fp16: bool = False,
        resume: str = None,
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

        # Initialize batch feature extractor
        self.feature_extractor = BatchFeatureExtractor(
            vit_small_model=vit_small_model,
            vit_large_model=vit_large_model,
            device=device,
            use_fp16=use_fp16
        )

        if resume is not None:
            self.load_checkpoint(resume)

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

        # Training state
        self.epoch = 0
        self.best_val_loss = float('inf')

        # Performance tracking
        self.timing_stats = {
            'data_loading': [],
            'feature_extraction': [],
            'forward_pass': [],
            'backward_pass': [],
            'total_batch': []
        }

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
                memory_info['gpu_util'] = gpu.load * 100
            except:
                memory_info['gpu_mb'] = torch.cuda.memory_allocated(0) / 1024 / 1024
                memory_info['gpu_util'] = 0.0

        return memory_info

    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch"""
        self.upsampler.train()

        total_loss = 0.0
        total_gram_loss = 0.0
        total_mse_loss = 0.0
        total_cos_loss = 0.0
        num_batches = 0

        # Performance timing
        epoch_start = time.time()
        total_data_time = 0
        total_feature_time = 0
        total_forward_time = 0
        total_backward_time = 0

        pbar = tqdm(self.train_loader, desc=f"Train Epoch {self.epoch}")
        
        for batch in pbar:
            batch_start = time.time()
            
            # Data loading time
            data_load_time = time.time() - batch_start
            total_data_time += data_load_time
            
            # Extract features from images (this is the key optimization!)
            feature_start = time.time()
            lr_features, hr_features = self.feature_extractor.extract_batch_features(
                batch['img_lr'], batch['img_hr']
            )
            feature_time = time.time() - feature_start
            total_feature_time += feature_time
            
            # Get guidance image if available
            lr_image = batch.get('lr_image')
            if lr_image is not None:
                lr_image = lr_image.to(self.device, non_blocking=True)

            # Forward pass
            forward_start = time.time()
            self.optimizer_up.zero_grad()
            
            lr_features_upsampled = self.upsampler(lr_image, lr_features)
            
            # Compute losses
            if self.lambda_gram > 0:
                gram_loss = self.lambda_gram * self.gram_loss(
                    teacher=hr_features, 
                    student=lr_features_upsampled
                )
            else:
                gram_loss = torch.tensor(0.0, device=self.device)
            
            if self.lambda_l2 > 0:
                mse_loss = self.lambda_l2 * self.criterion_l2(lr_features_upsampled, hr_features)
            else:
                mse_loss = torch.tensor(0.0, device=self.device)


            if self.lambda_cos > 0:  
                hr_embed = hr_features.view(hr_features.size(0), -1)
                lr_upsampled_embed = lr_features_upsampled.view(lr_features_upsampled.size(0), -1)
                # Reconstruction loss
                cos_loss = self.lambda_cos * self.criterion_cos(
                    lr_upsampled_embed, hr_embed, 
                    target=torch.ones(hr_embed.size(0), device=self.device)
                )
            else:
                cos_loss = torch.tensor(0.0, device=self.device)

            loss = gram_loss + mse_loss + cos_loss
            forward_time = time.time() - forward_start
            total_forward_time += forward_time
            
            # Backward pass
            backward_start = time.time()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.upsampler.parameters(), 1.0)
            self.optimizer_up.step()
            backward_time = time.time() - backward_start
            total_backward_time += backward_time

            # Clear computation graph
            loss.detach_()

            # Periodic memory cleanup
            if num_batches % 100 == 0 and self.device == 'cuda':
                torch.cuda.empty_cache()

            total_gram_loss += gram_loss.item()
            total_mse_loss += mse_loss.item()
            total_cos_loss += cos_loss.item()
            total_loss += loss.item()
            num_batches += 1
            
            batch_total_time = time.time() - batch_start

            pbar.set_postfix({
                'gram': f"{gram_loss.item():.4f}",
                'mse': f"{mse_loss.item():.4f}",
                'cos': f"{cos_loss.item():.4f}",
                'feat_t': f"{feature_time:.3f}s",
                'total_t': f"{batch_total_time:.3f}s"
            })

        epoch_time = time.time() - epoch_start
        
        # Store timing statistics
        self.timing_stats['data_loading'].append(total_data_time)
        self.timing_stats['feature_extraction'].append(total_feature_time)
        self.timing_stats['forward_pass'].append(total_forward_time)
        self.timing_stats['backward_pass'].append(total_backward_time)
        self.timing_stats['total_batch'].append(epoch_time)

        avg_loss = total_loss / num_batches
        avg_gram_loss = total_gram_loss / num_batches
        avg_mse_loss = total_mse_loss / num_batches
        avg_cos_loss = total_cos_loss / num_batches

        # Log to tensorboard
        self.writer.add_scalar('Train/Loss', avg_loss, self.epoch)
        self.writer.add_scalar('Train/Gram_Loss', avg_gram_loss, self.epoch)
        self.writer.add_scalar('Train/MSE_Loss', avg_mse_loss, self.epoch)
        self.writer.add_scalar('Train/Cos_Loss', avg_cos_loss, self.epoch)
        self.writer.add_scalar('Train/Learning_Rate', self.optimizer_up.param_groups[0]['lr'], self.epoch)
        
        # Log timing
        self.writer.add_scalar('Timing/Data_Loading', total_data_time, self.epoch)
        self.writer.add_scalar('Timing/Feature_Extraction', total_feature_time, self.epoch)
        self.writer.add_scalar('Timing/Forward_Pass', total_forward_time, self.epoch)
        self.writer.add_scalar('Timing/Backward_Pass', total_backward_time, self.epoch)
        self.writer.add_scalar('Timing/Total_Epoch', epoch_time, self.epoch)

        return {
            'loss': avg_loss,
            'gram_loss': avg_gram_loss,
            'mse_loss': avg_mse_loss,
            'cos_loss': avg_cos_loss,
            'epoch_time': epoch_time,
            'feature_extraction_time': total_feature_time
        }

    def validate(self) -> Dict[str, float]:
        """Validate with integrated feature extraction"""
        self.upsampler.eval()
        


        total_loss = 0.0
        total_gram_loss = 0.0
        total_mse_loss = 0.0
        total_cos_loss = 0.0
        num_batches = 0

        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc="Validation")
            
            for batch in pbar:
                # Extract features from images
                lr_features, hr_features = self.feature_extractor.extract_batch_features(
                    batch['img_lr'], batch['img_hr']
                )
                
                lr_image = batch.get('lr_image')
                if lr_image is not None:
                    lr_image = lr_image.to(self.device, non_blocking=True)

                lr_features_upsampled = self.upsampler(lr_image, lr_features)
                
                if self.lambda_gram > 0:
                    gram_loss = self.lambda_gram * self.gram_loss(
                        teacher=hr_features, 
                        student=lr_features_upsampled
                    )
                else:
                    gram_loss = torch.tensor(0.0, device=self.device)

                if self.lambda_l2 > 0:
                    mse_loss = self.lambda_l2 * self.criterion_l2(lr_features_upsampled, hr_features)
                else:
                    mse_loss = torch.tensor(0.0, device=self.device)

                if self.lambda_cos > 0:
                    hr_embed = hr_features.view(hr_features.size(0), -1)
                    lr_upsampled_embed = lr_features_upsampled.view(lr_features_upsampled.size(0), -1)
                    cos_loss = self.lambda_cos * self.criterion_cos(
                        lr_upsampled_embed, hr_embed,
                        target=torch.ones(hr_embed.size(0), device=self.device)
                    )
                else:
                    cos_loss = torch.tensor(0.0, device=self.device)

                loss = gram_loss + mse_loss + cos_loss

                total_gram_loss += gram_loss.item()
                total_mse_loss += mse_loss.item()
                total_cos_loss += cos_loss.item()
                total_loss += loss.item()
                num_batches += 1

                pbar.set_postfix({
                    'val_loss': f"{loss.item():.4f}",
                    'gram': f"{gram_loss.item():.4f}",
                    'mse': f"{mse_loss.item():.4f}",
                    'cos': f"{cos_loss.item():.4f}"
                })

        avg_loss = total_loss / num_batches
        avg_gram_loss = total_gram_loss / num_batches
        avg_mse_loss = total_mse_loss / num_batches
        avg_cos_loss = total_cos_loss / num_batches

        # Log to tensorboard
        self.writer.add_scalar('Val/Loss', avg_loss, self.epoch)
        self.writer.add_scalar('Val/Gram_Loss', avg_gram_loss, self.epoch)
        self.writer.add_scalar('Val/MSE_Loss', avg_mse_loss, self.epoch)
        self.writer.add_scalar('Val/Cos_Loss', avg_cos_loss, self.epoch)

        return {
            'loss': avg_loss,
            'gram_loss': avg_gram_loss,
            'mse_loss': avg_mse_loss,
            'cos_loss': avg_cos_loss
        }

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
            print(f"Saving best model to {best_path}")
            torch.save(checkpoint, best_path)

    def load_checkpoint(self, checkpoint_path: str):
        """Load model checkpoint"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.upsampler.load_state_dict(checkpoint['upsampler_state_dict'])
        self.optimizer_up.load_state_dict(checkpoint['optimizer_up_state_dict'])
        self.scheduler_up.load_state_dict(checkpoint['scheduler_up_state_dict'])
        self.epoch = checkpoint['epoch']
        self.best_val_loss = checkpoint['best_val_loss']
        
        if 'timing_stats' in checkpoint:
            self.timing_stats = checkpoint['timing_stats']
        
        print(f"Checkpoint loaded: {checkpoint_path}")

    def train(self, num_epochs: int):
        """Train the model with performance monitoring"""
        print(f"Starting training for {num_epochs} epochs with experiment name {self.exp_name}")
        
        for epoch in range(num_epochs):
            self.epoch = epoch + 1
            
            # Training
            train_metrics = self.train_epoch()
            
            # Validation
            val_metrics = self.validate()
            
            # Learning rate scheduling
            self.scheduler_up.step()
            
            # Save best model
            if val_metrics['loss'] < self.best_val_loss:
                self.best_val_loss = val_metrics['loss']
                self.save_checkpoint(is_best=True)
            
            # Memory monitoring
            memory_info = self.monitor_memory()
            self.writer.add_scalar('Memory/RAM_MB', memory_info['ram_mb'], self.epoch)
            self.writer.add_scalar('Memory/GPU_MB', memory_info['gpu_mb'], self.epoch)
            if 'gpu_util' in memory_info:
                self.writer.add_scalar('Memory/GPU_Util', memory_info['gpu_util'], self.epoch)
            
            print(f"Epoch {self.epoch}/{num_epochs} - "
                  f"Train Loss: {train_metrics['loss']:.4f}, "
                  f"Val Loss: {val_metrics['loss']:.4f}, "
                  f"Feature Time: {train_metrics['feature_extraction_time']:.2f}s, "
                  f"Total Time: {train_metrics['epoch_time']:.2f}s")

        print("Training completed!")
        self.writer.close()


def main():

    parser = argparse.ArgumentParser(description='SuperFeat Training')

    # Main arguments
    parser.add_argument('--exp_name', type=str, required=True, help='Experiment name')
    parser.add_argument('--image_dir', type=str, required=True, help='Path to image directory')
    parser.add_argument('--device', type=str, default='cuda', help='Device to use')
    parser.add_argument('--checkpoint_dir', type=str, default='./logs/models', help='Checkpoint directory')
    parser.add_argument('--log_dir', type=str, default='./logs', help='Log directory')
    parser.add_argument('--use_fp16', action='store_true', help='Use FP16 for feature extraction')
    parser.add_argument('--num_workers', type=int, default=8, help='Number of data loading workers')    
    parser.add_argument('--resume', type=str, default=None, help='Path to checkpoint to resume from')

    # Model arguments
    parser.add_argument('--scale_factor', type=int, default=2,
                        help='Upsampling scale factor')
    parser.add_argument('--num_blocks', type=int, default=1,
                        help='Number of conv blocks in upsampler')

    # Training arguments
    parser.add_argument('--batch_size', type=int, default=256, help='Batch size')
    parser.add_argument('--epochs', type=int, default=5, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--vit_small_model', type=str, default='vits_lvd', help='ViT small model name')
    parser.add_argument('--vit_large_model', type=str, default='vits_lvd', help='ViT large model name')
    parser.add_argument('--lambda_l2', type=float, default=0.0, help='Lambda for L2 loss')
    parser.add_argument('--lambda_cos', type=float, default=1.0, help='Lambda for Cosine Embedding Loss')
    parser.add_argument('--lambda_gram', type=float, default=0.0, help='Lambda for Gram Loss')
    parser.add_argument('--lr_size', type=int, default=224, help='Size for low-resolution images')
    parser.add_argument('--hr_size', type=int, default=448, help='Size for high-resolution images')
    parser.add_argument('--use_predefined_split', action='store_true', help='Use predefined split')

    args = parser.parse_args()
    
    print("SuperFeat Training")
    print("=" * 50)
    
    # Create dataloaders
    train_loader, val_loader, info = create_dataloaders(
        image_dir=args.image_dir,
        batch_size=args.batch_size,
        lr_size=args.lr_size,
        hr_size=args.hr_size,
        num_workers=args.num_workers,
        vit_small_model=args.vit_small_model,
        vit_large_model=args.vit_large_model,
        use_predefined_split=args.use_predefined_split
    )
    
    # Initialize model
    upsampler = UpSampler_Model(
        in_channels=info['feature_shapes']['lr_features'][-1],
        scale_factor=args.scale_factor,
        num_blocks=args.num_blocks,
        residual=False,
    )

    upsampler = LiFT(
        in_channels=info['feature_shapes']['lr_features'][-1],
        patch_size=16
    )
    

    # Initialize trainer
    trainer = SuperFeatTrainer(
        upsampler=upsampler,
        train_loader=train_loader,
        val_loader=val_loader,
        device=args.device,
        learning_rate=args.lr,
        checkpoint_dir=args.checkpoint_dir,
        log_dir=args.log_dir,
        lambda_l2=args.lambda_l2,
        lambda_cos=args.lambda_cos,
        lambda_gram=args.lambda_gram,
        vit_small_model=args.vit_small_model,
        vit_large_model=args.vit_large_model,
        use_fp16=args.use_fp16,
        resume=args.resume,
        exp_name=args.exp_name
    )
    
    # Train
    trainer.train(num_epochs=args.epochs)


if __name__ == "__main__":
    main()
