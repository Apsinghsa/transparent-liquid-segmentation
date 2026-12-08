"""Train CUT on one host with one torchrun process per GPU."""

import fcntl
import os
import shutil
import tempfile
import time
from contextlib import contextmanager
from copy import copy
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from data import find_dataset_using_name
from models import create_model
from options.train_options import TrainOptions
from util.visualizer import Visualizer


class DistributedOptions(TrainOptions):
    def initialize(self, parser):
        parser = super().initialize(parser)
        parser.set_defaults(batch_size=32, num_threads=2, display_id=0)
        parser.add_argument(
            "--stop_after_epoch", type=int,
            help="stop after this epoch without changing the learning-rate schedule",
        )
        parser.add_argument(
            "--initialize_from", type=Path,
            help="start a new schedule with the network weights from a distributed training checkpoint",
        )
        return parser

    def gather_options(self):
        opt = super().gather_options()
        if opt.model != "cut":
            self.parser.error("the distributed launcher supports the CUT model")
        if opt.epoch_count != 1 or opt.pretrained_name is not None or opt.epoch != "latest":
            self.parser.error("use --continue_train to resume the latest distributed checkpoint")
        if opt.continue_train and opt.initialize_from is not None:
            self.parser.error("--initialize_from starts a new run and cannot be used with --continue_train")
        if opt.n_epochs < 0 or opt.n_epochs_decay < 0 or opt.n_epochs + opt.n_epochs_decay < 1:
            self.parser.error("set a positive total number of epochs")
        return opt


@contextmanager
def experiment_lock(directory, rank):
    if rank != 0:
        yield
        return

    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def save_checkpoint(directory, model, epoch, schedule):
    # Publish both checkpoint files together so a failed write leaves the last epoch usable.
    generation = Path(tempfile.mkdtemp(prefix=f"epoch-{epoch:04d}-", dir=directory))
    try:
        networks = {
            name: getattr(model, f"net{name}").module.state_dict()
            for name in model.model_names
        }
        torch.save(
            {
                "epoch": epoch,
                "schedule": schedule,
                "networks": networks,
                "optimizers": [optimizer.state_dict() for optimizer in model.optimizers],
                "schedulers": [scheduler.state_dict() for scheduler in model.schedulers],
            },
            generation / "training.pth",
        )
        torch.save(networks["G"], generation / "net_G.pth")
        staged_link = generation / "latest"
        staged_link.symlink_to(generation.name, target_is_directory=True)
        os.replace(staged_link, directory / "latest")
    except Exception:
        shutil.rmtree(generation)
        raise


def initialize_model(opt, first_batch, checkpoint, rank):
    model = create_model(opt)
    model.data_dependent_initialize(first_batch)
    setup_options = copy(opt)
    setup_options.continue_train = False
    model.setup(setup_options)

    for name in model.model_names:
        attribute = f"net{name}"
        network = getattr(model, attribute)
        if checkpoint is not None:
            network.load_state_dict(checkpoint["networks"][name])
        setattr(model, attribute, DistributedDataParallel(
            network, device_ids=[rank], broadcast_buffers=False,
        ))

    if opt.continue_train:
        for optimizer, state in zip(model.optimizers, checkpoint["optimizers"], strict=True):
            optimizer.load_state_dict(state)
        for scheduler, state in zip(model.schedulers, checkpoint["schedulers"], strict=True):
            scheduler.load_state_dict(state)
    return model


def train(opt, options, rank, world_size):
    directory = Path(opt.checkpoints_dir) / opt.name
    global_batch = opt.batch_size
    batch_per_gpu = global_batch // world_size
    schedule = {
        "world_size": world_size,
        "global_batch": global_batch,
        "n_epochs": opt.n_epochs,
        "n_epochs_decay": opt.n_epochs_decay,
        "lr_policy": opt.lr_policy,
        "lr_decay_iters": opt.lr_decay_iters,
    }
    if rank == 0:
        if not opt.continue_train and any(
            entry.name != ".training.lock" for entry in directory.iterdir()
        ):
            raise FileExistsError(f"{directory} already contains an experiment. Use a new name or --continue_train.")
        options.print_options(opt)
        if not opt.continue_train:
            (directory / "latest_net_G.pth").symlink_to("latest/net_G.pth")
    dist.barrier()

    checkpoint = None
    start_epoch = 1
    if opt.continue_train:
        checkpoint = torch.load(directory / "latest" / "training.pth", map_location="cpu", weights_only=True)
        if checkpoint["schedule"] != schedule:
            raise ValueError("Resume with the same GPU count, batch size and learning-rate schedule.")
        start_epoch = checkpoint["epoch"] + 1
        if rank == 0:
            print(f"Resuming from completed epoch {start_epoch - 1}.")
    elif opt.initialize_from is not None:
        checkpoint = torch.load(opt.initialize_from, map_location="cpu", weights_only=True)
        if rank == 0:
            print(f"Starting a new schedule from the epoch {checkpoint['epoch']} network weights.")

    end_epoch = opt.n_epochs + opt.n_epochs_decay
    if opt.stop_after_epoch is not None:
        end_epoch = min(end_epoch, opt.stop_after_epoch)
    if start_epoch > end_epoch:
        raise ValueError(f"No epochs to run in the requested range {start_epoch} to {end_epoch}.")

    opt.batch_size = batch_per_gpu
    dataset = find_dataset_using_name(opt.dataset_mode)(opt)
    if not len(dataset):
        raise ValueError("The training dataset is empty.")
    sampler = DistributedSampler(dataset, shuffle=not opt.serial_batches)
    loader = DataLoader(
        dataset, batch_size=batch_per_gpu, sampler=sampler, num_workers=opt.num_threads,
        multiprocessing_context="spawn" if opt.num_threads else None,
    )
    visualizer = Visualizer(opt) if rank == 0 else None
    model = None
    for epoch in range(start_epoch, end_epoch + 1):
        sampler.set_epoch(epoch)
        dataset.current_epoch = epoch
        torch.cuda.reset_peak_memory_stats()
        dist.barrier()
        started = time.perf_counter()
        samples = 0
        for step, batch in enumerate(loader, start=1):
            # PatchNCE reshapes by the local batch size, including the final partial batch.
            opt.batch_size = batch["A"].size(0)
            if model is None:
                model = initialize_model(opt, batch, checkpoint, rank)
                checkpoint = None
            model.set_input(batch)
            model.optimize_parameters()
            samples += opt.batch_size * world_size
        opt.batch_size = batch_per_gpu
        model.update_learning_rate()
        if rank == 0:
            model.compute_visuals()
            visualizer.display_current_results(model.get_current_visuals(), epoch, save_result=True)
            visualizer.print_current_losses(
                epoch, samples, model.get_current_losses(), (time.perf_counter() - started) / samples, 0,
            )
            save_checkpoint(directory, model, epoch, schedule)

        peak = torch.tensor([torch.cuda.max_memory_reserved()], device=rank)
        peaks = torch.empty(world_size, dtype=peak.dtype, device=rank)
        dist.all_gather_into_tensor(peaks, peak)
        if rank == 0:
            elapsed = time.perf_counter() - started
            memory = ", ".join(f"{value / 2**20:.0f}" for value in peaks.tolist())
            print(
                f"Epoch {epoch}: {samples} samples in {step} steps, {elapsed:.2f} s "
                f"({samples / elapsed:.2f} samples/s); peak reserved MiB by rank: {memory}",
                flush=True,
            )


def main():
    options = DistributedOptions()
    opt = options.gather_options()
    if "LOCAL_RANK" not in os.environ:
        options.parser.error("launch with torchrun --standalone --nproc-per-node=<GPU count>")
    rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["LOCAL_WORLD_SIZE"])
    if int(os.environ["WORLD_SIZE"]) != world_size:
        options.parser.error("the distributed launcher supports one host")
    if opt.batch_size < world_size or opt.batch_size % world_size:
        options.parser.error("--batch_size is global and must be a positive multiple of the GPU count")
    opt.isTrain = True
    opt.gpu_ids = [rank]
    if opt.suffix:
        opt.name += "_" + opt.suffix.format(**vars(opt))

    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    try:
        with experiment_lock(Path(opt.checkpoints_dir) / opt.name, rank):
            train(opt, options, rank, world_size)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
