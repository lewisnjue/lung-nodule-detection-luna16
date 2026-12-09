import argparse
import datetime
import logging
import math
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.optim import SGD
from torch.utils.data import DataLoader, DistributedSampler
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from lung_nodule_detection_luna16.dsets import LunaDataset
from lung_nodule_detection_luna16.model import LunaModel

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s:%(lineno)03d:%(funcName)s %(message)s",
)
log = logging.getLogger(__name__)

# Used for computeBatchLoss and logMetrics to index into metrics_t/metrics_a
METRICS_LABEL_NDX = 0
METRICS_PRED_NDX = 1
METRICS_LOSS_NDX = 2
METRICS_SIZE = 3


def initDataLoaderWorker(_worker_id):
    torch.set_num_threads(1)


class LunaTrainingApp:
    def __init__(self, sys_argv=None) -> None:
        if sys_argv is None:
            sys_argv = sys.argv[1:]

        parser = argparse.ArgumentParser()
        parser.add_argument(
            "--num-workers",
            help="Number of data-loader workers per GPU process",
            default=2,
            type=int,
        )
        parser.add_argument(
            "--batch-size",
            help="Batch size per GPU process",
            default=32,
            type=int,
        )
        parser.add_argument(
            "--epochs",
            help="Number of epochs to train for",
            default=1,
            type=int,
        )
        parser.add_argument(
            "--tb-prefix",
            default="logs",
            help="Data prefix to use for TensorBoard run. Defalt to logs",
        )
        parser.add_argument(
            "--checkpoint-dir",
            default="models/luna_classification",
            help="Directory for timestamped epoch and best checkpoints.",
        )
        parser.add_argument(
            "comment",
            help="Comment suffix for TensorBoard run.",
            nargs="?",
            default="Nodules",
        )
        parser.add_argument(
            '--balanced',
            help="Balance the training data to half positve, half negative.",
            action='store_true',
            default=False,
        )
        parser.add_argument('--augmented', help="Augment the training data.",
            action='store_true', default=False)
        parser.add_argument('--augment-flip', help="Randomly flip the data left-right, up-down, and front-back.",
            action='store_true', default=False)
        parser.add_argument('--augment-offset', help="Randomly offset the data slightly along the X and Y axes.",
            action='store_true', default=False)
        parser.add_argument('--augment-scale', help="Randomly increase or decrease the size of the candidate.",
            action='store_true', default=False)
        parser.add_argument('--augment-rotate', help="Randomly rotate the data around the head-foot axis.",
            action='store_true', default=False)
        parser.add_argument('--augment-noise', help="Randomly add noise to the data.",
            action='store_true', default=False)
        parser.add_argument(
            "--no-amp",
            help="Disable CUDA mixed-precision training.",
            action="store_false",
            dest="amp",
            default=True,
        )
        parser.add_argument(
            "--compile",
            help="Compile the model with torch.compile (may increase startup time).",
            action="store_true",
            default=False,
        )

        self.cli_args = parser.parse_args(sys_argv)
        self.time_str = datetime.datetime.now().strftime("%Y-%m-%d_%H.%M.%S")

        self.trn_writer = None
        self.val_writer = None
        self.totalTrainingSamples_count = 0
        self.best_validation_loss = math.inf
        self.augmentation_dict = {}
        if self.cli_args.augmented or self.cli_args.augment_flip:
            self.augmentation_dict['flip'] = True
        if self.cli_args.augmented or self.cli_args.augment_offset:
            self.augmentation_dict['offset'] = 0.1
        if self.cli_args.augmented or self.cli_args.augment_scale:
            self.augmentation_dict['scale'] = 0.2
        if self.cli_args.augmented or self.cli_args.augment_rotate:
            self.augmentation_dict['rotate'] = True
        if self.cli_args.augmented or self.cli_args.augment_noise:
            self.augmentation_dict['noise'] = 25.0

        self.use_cuda = torch.cuda.is_available()
        self.world_size = int(os.environ.get("WORLD_SIZE", "1"))
        self.rank = int(os.environ.get("RANK", "0"))
        self.local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        self.distributed = self.world_size > 1

        if self.use_cuda:
            if self.local_rank >= torch.cuda.device_count():
                raise RuntimeError(
                    f"LOCAL_RANK={self.local_rank} but only "
                    f"{torch.cuda.device_count()} CUDA device(s) are visible"
                )
            torch.cuda.set_device(self.local_rank)
            self.device = torch.device("cuda", self.local_rank)
            torch.backends.cudnn.benchmark = True
        else:
            self.device = torch.device("cpu")

        if self.distributed:
            dist.init_process_group(
                backend="nccl" if self.use_cuda else "gloo",
                init_method="env://",
            )

        self.use_amp = self.cli_args.amp and self.use_cuda
        self.grad_scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.loss_func = nn.CrossEntropyLoss(reduction="none")

        self.model = self.initModel()
        self.optimizer = self.initOptimizer()

    def initModel(self):
        model = LunaModel()
        if self.use_cuda:
            model = model.to(
                self.device,
                memory_format=torch.channels_last_3d,
            )
        if self.distributed:
            model = DistributedDataParallel(
                model,
                device_ids=[self.local_rank] if self.use_cuda else None,
                output_device=self.local_rank if self.use_cuda else None,
                gradient_as_bucket_view=True,
            )
        if self.cli_args.compile:
            model = torch.compile(model)

        if self.is_main_process:
            log.info(
                "Using %s, world size %d, AMP %s, torch.compile %s",
                self.device,
                self.world_size,
                self.use_amp,
                self.cli_args.compile,
            )
        return model

    def initOptimizer(self):
        return SGD(self.model.parameters(), lr=0.001, momentum=0.99)

    @property
    def is_main_process(self):
        return self.rank == 0

    def initTrainDl(self):
        train_ds = LunaDataset(
            val_stride=10,
            isValSet_bool=False,
            ratio_int=int(self.cli_args.balanced),
            augmentation_dict=self.augmentation_dict,
        )
        sampler = (
            DistributedSampler(train_ds, shuffle=True)
            if self.distributed
            else None
        )

        train_dl = DataLoader(
            train_ds,
            batch_size=self.cli_args.batch_size,
            shuffle=sampler is None,
            sampler=sampler,
            num_workers=self.cli_args.num_workers,
            pin_memory=self.use_cuda,
            persistent_workers=self.cli_args.num_workers > 0,
            prefetch_factor=2 if self.cli_args.num_workers > 0 else None,
            worker_init_fn=initDataLoaderWorker,
        )
        return train_dl

    def initValDl(self):
        val_ds = LunaDataset(
            val_stride=10,
            isValSet_bool=True,
        )
        sampler = (
            DistributedSampler(val_ds, shuffle=False)
            if self.distributed
            else None
        )

        val_dl = DataLoader(
            val_ds,
            batch_size=self.cli_args.batch_size,
            sampler=sampler,
            num_workers=self.cli_args.num_workers,
            pin_memory=self.use_cuda,
            persistent_workers=self.cli_args.num_workers > 0,
            prefetch_factor=2 if self.cli_args.num_workers > 0 else None,
            worker_init_fn=initDataLoaderWorker,
        )
        return val_dl

    def initTensorboardWriters(self):
        if self.trn_writer is None:
            log_dir = os.path.join("runs", self.cli_args.tb_prefix, self.time_str)

            self.trn_writer = SummaryWriter(
                log_dir=f"{log_dir}-trn_cls-{self.cli_args.comment}"
            )
            self.val_writer = SummaryWriter(
                log_dir=f"{log_dir}-val_cls-{self.cli_args.comment}"
            )

    def main(self):
        if self.is_main_process:
            log.info(f"Starting {type(self).__name__}, {self.cli_args}")

        train_dl = self.initTrainDl()
        val_dl = self.initValDl()

        for epoch_ndx in range(1, self.cli_args.epochs + 1):
            if isinstance(train_dl.sampler, DistributedSampler):
                train_dl.sampler.set_epoch(epoch_ndx)
            if self.is_main_process:
                log.info(
                    "Epoch %d of %d, %d/%d batches, global batch size %d",
                    epoch_ndx,
                    self.cli_args.epochs,
                    len(train_dl),
                    len(val_dl),
                    self.cli_args.batch_size * self.world_size,
                )

            trnMetrics_t = self.doTraining(epoch_ndx, train_dl)
            trnMetrics_t = self.gatherMetrics(trnMetrics_t)
            if self.is_main_process:
                self.logMetrics(epoch_ndx, "trn", trnMetrics_t)

            valMetrics_t = self.doValidation(epoch_ndx, val_dl)
            valMetrics_t = self.gatherMetrics(valMetrics_t)
            if self.is_main_process:
                self.logMetrics(epoch_ndx, "val", valMetrics_t)
                validation_loss = valMetrics_t[METRICS_LOSS_NDX].mean().item()
                is_best = validation_loss < self.best_validation_loss
                if is_best:
                    self.best_validation_loss = validation_loss
                self.saveCheckpoint(epoch_ndx, validation_loss, is_best)

        if self.trn_writer is not None:
            self.trn_writer.close()
            self.val_writer.close()
        if self.distributed:
            dist.destroy_process_group()

    def saveCheckpoint(self, epoch_ndx, validation_loss, is_best):
        model = self.model
        while True:
            if isinstance(model, DistributedDataParallel):
                model = model.module
            elif hasattr(model, "_orig_mod"):
                model = model._orig_mod
            else:
                break

        checkpoint_dir = os.path.abspath(
            os.path.join(self.cli_args.checkpoint_dir, self.time_str)
        )
        os.makedirs(checkpoint_dir, exist_ok=True)
        checkpoint = {
            "epoch": epoch_ndx,
            "validation_loss": validation_loss,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "arguments": vars(self.cli_args),
            "augmentation_dict": self.augmentation_dict,
        }

        epoch_path = os.path.join(checkpoint_dir, f"epoch_{epoch_ndx:03d}.pt")
        self.writeCheckpoint(checkpoint, epoch_path)
        log.info("Saved epoch checkpoint to %s", epoch_path)

        if is_best:
            best_path = os.path.join(checkpoint_dir, "best.pt")
            self.writeCheckpoint(checkpoint, best_path)
            log.info(
                "Validation loss improved to %.6f; saved best checkpoint to %s",
                validation_loss,
                best_path,
            )

    @staticmethod
    def writeCheckpoint(checkpoint, checkpoint_path):
        temporary_path = f"{checkpoint_path}.tmp"
        torch.save(checkpoint, temporary_path)
        os.replace(temporary_path, checkpoint_path)

    def gatherMetrics(self, metrics_t):
        if not self.distributed:
            return metrics_t

        gathered = [None] * self.world_size
        dist.all_gather_object(gathered, metrics_t)
        if self.is_main_process:
            return torch.cat(gathered, dim=1)
        return None

    def doTraining(self, epoch_ndx, train_dl):
        self.model.train()
        trnMetrics_g = torch.zeros(
            METRICS_SIZE,
            len(train_dl.sampler),
            device=self.device,
        )
        train_progress = tqdm(
            train_dl,
            desc=f"E{epoch_ndx} Training",
            total=len(train_dl),
            disable=not self.is_main_process,
        )
        for batch_ndx, batch_tup in enumerate(train_progress):
            self.optimizer.zero_grad(set_to_none=True)

            loss_var = self.computeBatchLoss(
                batch_ndx,
                batch_tup,
                train_dl.batch_size,
                trnMetrics_g,
            )

            self.grad_scaler.scale(loss_var).backward()
            self.grad_scaler.step(self.optimizer)
            self.grad_scaler.update()

        if self.is_main_process:
            self.totalTrainingSamples_count += len(train_dl.dataset)
        return trnMetrics_g.to("cpu")

    def doValidation(self, epoch_ndx, val_dl):
        with torch.no_grad():
            self.model.eval()
            valMetrics_g = torch.zeros(
                METRICS_SIZE,
                len(val_dl.sampler),
                device=self.device,
            )
            val_progress = tqdm(
                val_dl,
                desc=f"E{epoch_ndx} Validation",
                total=len(val_dl),
                disable=not self.is_main_process,
            )
            for batch_ndx, batch_tup in enumerate(val_progress):
                self.computeBatchLoss(
                    batch_ndx,
                    batch_tup,
                    val_dl.batch_size,
                    valMetrics_g,
                )

        return valMetrics_g.to("cpu")

    def computeBatchLoss(self, batch_ndx, batch_tup, batch_size, metrics_g):
        input_t, label_t, _series_list, _center_list = batch_tup

        input_g = input_t.to(self.device, non_blocking=True)
        label_g = label_t.to(self.device, non_blocking=True)

        if self.use_cuda:
            input_g = input_g.to(memory_format=torch.channels_last_3d)

        with torch.autocast(
            device_type=self.device.type,
            dtype=torch.float16,
            enabled=self.use_amp,
        ):
            logits_g, probability_g = self.model(input_g)
            loss_g = self.loss_func(logits_g, label_g[:, 1])

        start_ndx = batch_ndx * batch_size
        end_ndx = start_ndx + label_t.size(0)

        metrics_g[METRICS_LABEL_NDX, start_ndx:end_ndx] = label_g[:, 1].detach()
        metrics_g[METRICS_PRED_NDX, start_ndx:end_ndx] = probability_g[:, 1].detach()
        metrics_g[METRICS_LOSS_NDX, start_ndx:end_ndx] = loss_g.detach()

        return loss_g.mean()

    def logMetrics(
        self,
        epoch_ndx,
        mode_str,
        metrics_t,
        classificationThreshold=0.5,
    ):
        self.initTensorboardWriters()
        log.info(
            "E{} {}".format(
                epoch_ndx,
                type(self).__name__,
            )
        )

        negLabel_mask = metrics_t[METRICS_LABEL_NDX] <= classificationThreshold
        negPred_mask = metrics_t[METRICS_PRED_NDX] <= classificationThreshold

        posLabel_mask = ~negLabel_mask
        posPred_mask = ~negPred_mask

        neg_count = int(negLabel_mask.sum())
        pos_count = int(posLabel_mask.sum())

        neg_correct = int((negLabel_mask & negPred_mask).sum())
        pos_correct = int((posLabel_mask & posPred_mask).sum())
        trueNeg_count = int((negLabel_mask & negPred_mask).sum())
        truePos_count = int((posLabel_mask & posPred_mask).sum())

        falseNeg_count = pos_count - pos_correct
        falsePos_count = neg_count - neg_correct

        metrics_dict = {}
        metrics_dict["loss/all"] = metrics_t[METRICS_LOSS_NDX].mean()
        metrics_dict["loss/neg"] = metrics_t[METRICS_LOSS_NDX, negLabel_mask].mean()
        metrics_dict["loss/pos"] = metrics_t[METRICS_LOSS_NDX, posLabel_mask].mean()

        metrics_dict['pr/recall'] = \
                truePos_count / np.float32(truePos_count + falseNeg_count)
        metrics_dict['pr/precision'] = \
                truePos_count / np.float32(truePos_count + falsePos_count)

        metrics_dict['pr/f1_score'] = \
                2 * (metrics_dict['pr/precision'] * metrics_dict['pr/recall']) / \
                (metrics_dict['pr/precision'] + metrics_dict['pr/recall'])

        metrics_dict["correct/all"] = (
            (pos_correct + neg_correct) / np.float32(metrics_t.shape[1]) * 100
        )
        metrics_dict["correct/neg"] = neg_correct / np.float32(neg_count) * 100
        try:
            metrics_dict["correct/pos"] = pos_correct / np.float32(pos_count) * 100
        except ZeroDivisionError:
            metrics_dict["correct/pos"] = 0

        log.info(
            f"E{epoch_ndx} {mode_str:8} {metrics_dict['loss/all']:.4f} loss, "
            f"{metrics_dict['correct/all']:-5.1f}% correct"
        )
        log.info(
            f"E{epoch_ndx} {mode_str + '_neg':8} {metrics_dict['loss/neg']:.4f} loss, "
            f"{metrics_dict['correct/neg']:-5.1f}% correct ({neg_correct} of {neg_count})"
        )
        log.info(
            f"E{epoch_ndx} {mode_str + '_pos':8} {metrics_dict['loss/pos']:.4f} loss, "
            f"{metrics_dict['correct/pos']:-5.1f}% correct ({pos_correct} of {pos_count})"
        )
        log.info(
            f"{metrics_dict['pr/precision']:.4f} precision, "
            f"{metrics_dict['pr/recall']:.4f} recall, "
            f"{metrics_dict['pr/f1_score']:.4f} f1_score"
        )

        writer = getattr(self, mode_str + "_writer")

        for key, value in metrics_dict.items():
            writer.add_scalar(key, value, self.totalTrainingSamples_count)

        writer.add_pr_curve(
            "pr",
            metrics_t[METRICS_LABEL_NDX],
            metrics_t[METRICS_PRED_NDX],
            self.totalTrainingSamples_count,
        )

        bins = [x / 50.0 for x in range(51)]

        negHist_mask = negLabel_mask & (metrics_t[METRICS_PRED_NDX] > 0.01)
        posHist_mask = posLabel_mask & (metrics_t[METRICS_PRED_NDX] < 0.99)

        if negHist_mask.any():
            writer.add_histogram(
                "is_neg",
                metrics_t[METRICS_PRED_NDX, negHist_mask],
                self.totalTrainingSamples_count,
                bins=bins,
            )
        if posHist_mask.any():
            writer.add_histogram(
                "is_pos",
                metrics_t[METRICS_PRED_NDX, posHist_mask],
                self.totalTrainingSamples_count,
                bins=bins,
            )


if __name__ == "__main__":
    LunaTrainingApp().main()
