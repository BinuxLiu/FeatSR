from __future__ import print_function

import os
import sys

cur_path = os.path.abspath(os.path.dirname(__file__))
root_path = os.path.split(cur_path)[0]
sys.path.append(root_path)

import torch
import torch.nn as nn
import torch.utils.data as data
import torch.backends.cudnn as cudnn

from torchvision import transforms
from core.data.dataloader import get_segmentation_dataset
from core.data.dataloader.cityscapes import CLASS_NAMES_INCLUDED
from core.models.model_zoo import get_segmentation_model
from core.utils.score import SegmentationMetric
from core.utils.visualize import get_color_pallete
from core.utils.logger import setup_logger
from core.utils.distributed import synchronize, get_rank, make_data_sampler, make_batch_data_sampler

from train_semantic import parse_args


class Evaluator(object):
    def __init__(self, args):
        self.args = args
        self.device = torch.device(args.device)

        # image transform
        input_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([.485, .456, .406], [.229, .224, .225]),
        ])

        # dataset and dataloader
        val_dataset = get_segmentation_dataset(args.dataset, split='val', mode='testval', transform=input_transform, use_upsampler=args.use_upsampler)
        val_sampler = make_data_sampler(val_dataset, False, args.distributed)
        val_batch_sampler = make_batch_data_sampler(val_sampler, images_per_batch=1)
        self.val_loader = data.DataLoader(dataset=val_dataset,
                                          batch_sampler=val_batch_sampler,
                                          num_workers=args.workers,
                                          pin_memory=True)

        # create network
        BatchNorm2d = nn.SyncBatchNorm if args.distributed else nn.BatchNorm2d
        self.model = get_segmentation_model(model=args.model, dataset=args.dataset, backbone=args.backbone, 
                                            pretrained=True, pretrained_base=False,
                                            local_rank=args.local_rank,
                                            norm_layer=BatchNorm2d,
                                            use_upsampler=args.use_upsampler).to(self.device)
        if args.distributed:
            self.model = nn.parallel.DistributedDataParallel(self.model,
                device_ids=[args.local_rank], output_device=args.local_rank)
        self.model.to(self.device)

        self.metric = SegmentationMetric(val_dataset.num_class)

        # Get class names for Cityscapes dataset
        if args.dataset.lower() == 'citys':
            self.class_names = CLASS_NAMES_INCLUDED
        else:
            # For other datasets, create generic class names
            self.class_names = [f'class_{i}' for i in range(val_dataset.num_class)]

    def eval(self):
        self.metric.reset()
        self.model.eval()
        if self.args.distributed:
            model = self.model.module
        else:
            model = self.model
        logger.info("Start validation, Total sample: {:d}".format(len(self.val_loader)))
        import time
        inference_times = []
        warmup_iters = 5  # Warmup stage
        for i, (image, target, filename) in enumerate(self.val_loader):

            image = image.to(self.device)
            target = target.to(self.device)

            with torch.no_grad():
                # Compute FLOPs
                from thop import profile
                if i == 0:
                    flops, params = profile(model, inputs=(image,), verbose=False)
                    logger.info(f"FLOPs: {flops / 1e9:.2f} GFLOPs, Params: {params / 1e6:.2f} M")
                # Warmup stage does not count time
                if i < warmup_iters:
                    _ = model(image)
                else:
                    start_time = time.time()
                    outputs = model(image)
                    end_time = time.time()
                    inference_times.append(end_time - start_time)
                if i < warmup_iters:
                    outputs = model(image)
            self.metric.update(outputs[0], target)
            pixAcc, mIoU = self.metric.get()
            logger.info("Sample: {:d}, validation pixAcc: {:.3f}, mIoU: {:.3f}".format(
                i + 1, pixAcc * 100, mIoU * 100))

            if self.args.save_pred:
                pred = torch.argmax(outputs[0], 1)
                pred = pred.cpu().data.numpy()

                predict = pred.squeeze(0)
                mask = get_color_pallete(predict, self.args.dataset)
                mask.save(os.path.join(outdir, os.path.splitext(filename[0])[0] + '.png'))

        if len(inference_times) > 0:
            avg_infer_time = sum(inference_times) / len(inference_times)
            logger.info(f"Average inference time per image (after {warmup_iters} warmup): {avg_infer_time:.4f} seconds")

        # Get final results and display per-class IoU
        pixAcc, mIoU = self.metric.get()
        class_iou = self.metric.get_class_iou()

        synchronize()

        logger.info("=" * 80)
        logger.info("FINAL EVALUATION RESULTS")
        logger.info("=" * 80)
        logger.info("Overall pixel accuracy: {:.3f}%".format(pixAcc * 100))
        logger.info("Mean IoU (mIoU): {:.3f}%".format(mIoU * 100))
        logger.info("")

        logger.info("Per-class IoU results:")
        logger.info("-" * 40)

        # Display IoU as a vertical table: each row is class name and IoU
        logger.info(f"{'Class Name':>20} | {'IoU (%)':>10}")
        logger.info("-" * 35)
        for name, iou in zip(self.class_names, class_iou):
            logger.info(f"{name:>20} | {iou.item()*100:9.2f}%")


if __name__ == '__main__':
    args = parse_args()
    num_gpus = int(os.environ["WORLD_SIZE"]) if "WORLD_SIZE" in os.environ else 1
    args.distributed = num_gpus > 1
    if not args.no_cuda and torch.cuda.is_available():
        cudnn.benchmark = True
        args.device = "cuda"
    else:
        args.distributed = False
        args.device = "cpu"
    if args.distributed:
        torch.cuda.set_device(args.local_rank)
        torch.distributed.init_process_group(backend="nccl", init_method="env://")
        synchronize()

    # TODO: optim code
    args.save_pred = True
    if args.save_pred:
        outdir = './logs/pred_pic/{}_{}_{}'.format(args.model, args.backbone, args.dataset)
        if not os.path.exists(outdir):
            os.makedirs(outdir)

    logger = setup_logger("semantic_segmentation", args.log_dir, get_rank(),
                          filename='{}_{}_{}_log.txt'.format(args.model, args.backbone, args.dataset), mode='a+')

    evaluator = Evaluator(args)
    evaluator.eval()
    torch.cuda.empty_cache()
