"""
Experiment 1, first run: SchNet predicting the HOMO-LUMO gap on QM9.

Run:   python train_gap.py
First run downloads QM9 (~134k molecules) and builds qm9.db. That one-time
step can take 10-30 minutes. Later runs start in seconds.
"""
import os

import torch
import torchmetrics
import pytorch_lightning as pl

import schnetpack as spk
import schnetpack.transform as trn
from schnetpack.datasets import QM9

# ---------------- settings you will change later ----------------
#NUM_TRAIN = 1000 (started with this now changed to 2000)     # start small; later 2000 and 5000
NUM_TRAIN = 2000
NUM_VAL = 1000
NUM_TEST = 1000       # raise to 10000 once everything works
CUTOFF = 5.0          # neighbor cutoff in Angstrom
N_FEATURES = 64       # size of each atom's learned feature vector
N_INTERACTIONS = 3    # message-passing layers
MAX_EPOCHS = 30
SEED = 42
WORKDIR = "./run_gap_2k"
# -----------------------------------------------------------------


def main():
    pl.seed_everything(SEED)
    os.makedirs(WORKDIR, exist_ok=True)

    # 1) DATA: load QM9, keep only the 'gap' property, in eV.
    #    ASENeighborList builds the graph: every atom within CUTOFF of another is an edge.
    #    RemoveOffsets subtracts the training-set mean so the network learns deviations.
    #    gap is intensive (doesn't grow with molecule size), so is_extensive=False.
    data = QM9(
        datapath="./qm9.db",
        batch_size=32,
        num_train=NUM_TRAIN,
        num_val=NUM_VAL,
        num_test=NUM_TEST,
        split_file=os.path.join(WORKDIR, "split.npz"),   # saved split = reproducible
        load_properties=[QM9.gap],
        remove_uncharacterized=True,  # drop the 3,054 molecules that failed QM9's own check
        property_units={QM9.gap: "eV"},
        transforms=[
            trn.ASENeighborList(cutoff=CUTOFF),
            trn.RemoveOffsets(QM9.gap, remove_mean=True, is_extensive=False),
            trn.CastTo32(),
        ],
        num_workers=0,        # 0 avoids multiprocessing problems on Windows/macOS
    )
    data.prepare_data()
    data.setup()

    # 2) MODEL: SchNet turns atoms + distances into per-atom features,
    #    then Atomwise maps each atom's features to a number and AVERAGES them.
    radial_basis = spk.nn.GaussianRBF(n_rbf=20, cutoff=CUTOFF)
    schnet = spk.representation.SchNet(
        n_atom_basis=N_FEATURES,
        n_interactions=N_INTERACTIONS,
        radial_basis=radial_basis,
        cutoff_fn=spk.nn.CosineCutoff(CUTOFF),
    )
    head = spk.atomistic.Atomwise(
        n_in=N_FEATURES, output_key=QM9.gap, aggregation_mode="avg"
    )
    model = spk.model.NeuralNetworkPotential(
        representation=schnet,
        input_modules=[spk.atomistic.PairwiseDistances()],
        output_modules=[head],
        postprocessors=[
            trn.CastTo64(),
            trn.AddOffsets(QM9.gap, add_mean=True, is_extensive=False),
        ],
    )

    # 3) TASK: loss, metric, optimizer.
    output = spk.task.ModelOutput(
        name=QM9.gap,
        loss_fn=torch.nn.MSELoss(),
        loss_weight=1.0,
        metrics={"MAE": torchmetrics.MeanAbsoluteError()},
    )
    task = spk.task.AtomisticTask(
        model=model,
        outputs=[output],
        optimizer_cls=torch.optim.AdamW,
        optimizer_args={"lr": 5e-4},
    )

    # 4) TRAIN on CPU, keep the best checkpoint by validation loss, log a CSV.
    trainer = pl.Trainer(
        accelerator="cpu",
        max_epochs=MAX_EPOCHS,
        default_root_dir=WORKDIR,
        logger=pl.loggers.CSVLogger(WORKDIR),
        callbacks=[
            pl.callbacks.ModelCheckpoint(
                dirpath=WORKDIR, filename="best", monitor="val_loss", save_top_k=1
            ),
            pl.callbacks.EarlyStopping(monitor="val_loss", patience=10),
        ],
    )
    trainer.fit(task, datamodule=data)

    # 5) TEST with the best checkpoint. val/test MAE are printed in eV.
    # weights_only=False is safe here: the checkpoint is one you just made yourself.
    trainer.test(task, datamodule=data, ckpt_path="best", weights_only=False)


if __name__ == "__main__":   # required on Windows
    main()
