import argparse
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tensorboardX import SummaryWriter
from torch.utils.data import DataLoader

from simple_position_evaluation import simple_evaluation
from src.dataset import PositionShapeDataset, disease_collate_fn
from src.losses import CosineSimilarityLoss, chamfer_distance
from src.models import NerfModels, get_disease_embeddings_config
from src.utils import PointCloudNormalizer, extract_data_from_df, fixed_seed, split_train_test
from src.utils.VtkHelper import VtkHelper


def move_to_device(inputs, device, non_blocking=True):
    """Move a dictionary of tensors to the target device."""
    return {key: value.to(device, non_blocking=non_blocking) for key, value in inputs.items()}


def get_parser():
    parser = argparse.ArgumentParser(
        description="Training script for diseased femur surface shape prediction (INR)"
    )

    # Training settings
    parser.add_argument("--n_iteration", type=int, default=31000, help="Number of training iterations")
    parser.add_argument("--batch_size", type=int, default=2, help="Batch size for training")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--val_freq", type=int, default=1000, help="Validation frequency in iterations")
    parser.add_argument("--disp_freq", type=int, default=100, help="Logging frequency in iterations")
    parser.add_argument("--num_workers", type=int, default=4, help="DataLoader worker count")
    parser.add_argument("--amp", action="store_true", help="Enable CUDA automatic mixed precision")

    # Directory settings
    parser.add_argument("--data_root", type=str, required=True, help="Data root directory")
    parser.add_argument("--info_root", type=str, required=True, help="Info root directory")
    parser.add_argument("--fold", type=str, default="fold0", help="K-fold name")
    parser.add_argument("--exp_name", type=str, required=True, help="Experiment name")

    # Dataset settings
    parser.add_argument("--domain_name", type=str, default="gluteus_medius_muscle", help="Structure name")
    parser.add_argument("--n_structure", type=int, default=1, help="Number of structures per entity")
    parser.add_argument("--n_vertex", type=int, default=8192, help="Number of vertices per structure")
    parser.add_argument("--norm", action="store_true", help="Enable point cloud normalization")
    parser.add_argument("--augment", action="store_true", help="Enable data augmentation")
    parser.add_argument("--valid_ratio", type=float, default=0.05, help="Validation split ratio")
    parser.add_argument("--diseased2healthy", action="store_true", help="Predict healthy from diseased shape")
    parser.add_argument("--grading_diff", action="store_true", help="Use disease grade difference as input")

    # Model settings
    parser.add_argument("--embedding_dim", type=int, default=32, help="Latent embedding dimension")
    parser.add_argument("--bn", action="store_true", help="Enable normalization layers")
    parser.add_argument("--dropout", type=float, default=0.0, help="Dropout rate")
    parser.add_argument("--inr_model", type=str, default="vanilla_mlp", help="INR architecture name")

    # Loss weights
    parser.add_argument("--use_cosine_similarity", action="store_true", help="Enable cosine similarity loss")
    parser.add_argument("--alpha", type=float, default=0.1, help="Weight for cosine similarity loss")
    parser.add_argument("--beta", type=float, default=0.1, help="Weight for Huber loss")
    parser.add_argument("--gamma", type=float, default=0.1, help="Weight for Chamfer loss")
    parser.add_argument("--delta", type=float, default=0.1, help="Weight for MAE loss")

    parser.add_argument("--debug", action="store_true", help="Enable debug mode")
    return parser


def main():
    args = get_parser().parse_args()
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    use_amp = bool(args.amp and use_cuda)
    if use_cuda:
        torch.backends.cudnn.benchmark = True

    init_vars = ["sex", "age", "height", "weight", "side", "kl", "crowe", "kl_diff", "crowe_diff", "disease_cat"]
    view_vars = ["vertex_id"]

    train_names = np.loadtxt(os.path.join(args.info_root, f"{args.domain_name}_{args.fold}_train.txt"), dtype=str)
    test_names = np.loadtxt(os.path.join(args.info_root, f"{args.domain_name}_{args.fold}_test.txt"), dtype=str)
    file_df = pd.read_excel(
        os.path.join(args.info_root, f"{args.domain_name}_{args.fold}.xlsx"),
        sheet_name=0,
        index_col=0,
    )

    shape_pairs = extract_data_from_df(
        file_df=file_df,
        domain_name=args.domain_name,
        fold=args.fold,
        data_root=args.data_root,
        train_names=train_names.tolist(),
        test_names=test_names.tolist(),
    )
    x_train_info, y_train_info, x_test_info, y_test_info, x_test_names = split_train_test(
        shape_pairs=shape_pairs,
        train_names=train_names,
        test_names=test_names,
    )

    n_patient = len(x_train_info) + len(x_test_info)
    model_save_dir = os.path.join(args.info_root, "trained_models", args.exp_name, f"{args.inr_model}_model")
    save_root = os.path.join(args.info_root, "outputs", args.exp_name, f"reconstructed_shape_{args.inr_model}")
    os.makedirs(model_save_dir, exist_ok=True)
    os.makedirs(save_root, exist_ok=True)

    train_size = int((1 - args.valid_ratio) * n_patient)
    val_size = n_patient - train_size
    print(f"Train cases: {train_size}, Val cases: {val_size}, Test cases: {len(x_test_info)}")
    normalizer = PointCloudNormalizer()

    with fixed_seed(args.seed, strict=False):
        val_mesh_ids = random.sample(range(len(x_train_info)), val_size)
        val_mesh_set = set(val_mesh_ids)
        train_mesh_ids = np.array([i for i in range(len(x_train_info)) if i not in val_mesh_set])

        train_dataset = PositionShapeDataset(
            info_lists=[x_train_info[train_mesh_ids], y_train_info[train_mesh_ids]],
            info_df=file_df,
            normalizer=normalizer,
            inner_shuffle=True,
            n_vertex=args.n_vertex,
            diseased2healthy=args.diseased2healthy,
            mode="train",
        )
        distributions = train_dataset.distributions
        val_dataset = PositionShapeDataset(
            info_lists=[x_train_info[val_mesh_ids], y_train_info[val_mesh_ids]],
            normalizer=normalizer,
            distributions=distributions,
            info_df=file_df,
            inner_shuffle=True,
            n_vertex=args.n_vertex,
            diseased2healthy=args.diseased2healthy,
            mode="val",
        )

        persistent = args.num_workers > 0
        train_dataloader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            collate_fn=disease_collate_fn,
            num_workers=args.num_workers,
            pin_memory=use_cuda,
            persistent_workers=persistent,
            shuffle=True,
        )
        val_dataloader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            collate_fn=disease_collate_fn,
            num_workers=args.num_workers,
            pin_memory=use_cuda,
            persistent_workers=persistent,
        )

        embeddings_config = get_disease_embeddings_config(n_patient=n_patient, n_vertex=args.n_vertex)
        if args.grading_diff:
            embeddings_config["kl_diff"] = 5
            embeddings_config["crowe_diff"] = 4
        active_keys = set(init_vars + view_vars)
        embeddings_config = {k: v for k, v in embeddings_config.items() if k in active_keys}

        model = NerfModels[args.inr_model](
            embeddings_config=embeddings_config,
            init_vars=init_vars,
            view_vars=view_vars,
            embedding_dim=args.embedding_dim,
            use_instance_norm=args.bn,
            dropout=args.dropout,
            device=device,
            w=256,
        ).to(device)

        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

        huber_loss_func = nn.HuberLoss(reduction="mean")
        mae_loss_func = nn.L1Loss(reduction="mean")
        cosine_similarity_loss_func = CosineSimilarityLoss(reduction="mean")
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=1000, T_mult=2)

        writer_dir = os.path.join("runs", args.exp_name, f"{args.n_vertex}_{args.domain_name}_{args.fold}", args.inr_model)
        writer = SummaryWriter(writer_dir)

        total_iter = args.n_iteration
        n_epoch = int(np.ceil(total_iter / len(train_dataloader)))
        epoch = 1
        best_val_loss = float("inf")
        zero_scalar = torch.zeros((), device=device)

        # Accumulate detached GPU tensors to avoid per-step host-device sync.
        train_loss_acc = zero_scalar.clone()
        huber_acc = zero_scalar.clone()
        cosine_acc = zero_scalar.clone()
        chamfer_acc = zero_scalar.clone()
        mae_acc = zero_scalar.clone()
        window_steps = 0

        train_iter = iter(train_dataloader)
        model.train()
        start = time.time()

        for itr in range(total_iter):
            try:
                inputs, targets = next(train_iter)
            except StopIteration:
                epoch += 1
                train_iter = iter(train_dataloader)
                inputs, targets = next(train_iter)

            inputs = move_to_device(inputs, device)
            targets = targets.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                outputs = model(inputs)
                huber_value = huber_loss_func(outputs, targets) * args.beta
                cosine_value = (
                    cosine_similarity_loss_func(outputs, targets) * args.alpha
                    if args.use_cosine_similarity
                    else zero_scalar
                )
                mae_value = mae_loss_func(outputs, targets) * args.delta
                reshaped_outputs = outputs.view(-1, args.n_vertex, 3)
                reshaped_targets = targets.view(-1, args.n_vertex, 3)
                chamfer_value = chamfer_distance(reshaped_outputs, reshaped_targets) * args.gamma
                combined_loss = chamfer_value + cosine_value + huber_value + mae_value

            scaler.scale(combined_loss).backward()
            scaler.step(optimizer)
            scaler.update()

            current_lr = scheduler.get_last_lr()[-1]
            scheduler.step()

            train_loss_acc += combined_loss.detach()
            huber_acc += huber_value.detach()
            cosine_acc += cosine_value.detach()
            chamfer_acc += chamfer_value.detach()
            mae_acc += mae_value.detach()
            window_steps += 1

            if (itr + 1) % args.disp_freq == 0:
                elapsed = time.time() - start
                avg_train = (train_loss_acc / window_steps).item()
                avg_huber = (huber_acc / window_steps).item()
                avg_cosine = (cosine_acc / window_steps).item()
                avg_chamfer = (chamfer_acc / window_steps).item()
                avg_mae = (mae_acc / window_steps).item()

                print(
                    f"[Epoch {epoch:2d}/{n_epoch}] [Iter {itr + 1:6d}/{total_iter:6d}] "
                    f"LR: {current_lr:.6f} | Loss: {avg_train:.6f} | Chamfer: {avg_chamfer:.6f} | "
                    f"Huber: {avg_huber:.6f} | MAE: {avg_mae:.6f} | Cosine: {avg_cosine:.6f} | "
                    f"Time: {elapsed:.2f}s"
                )
                writer.add_scalar("train_loss", avg_train, itr + 1)
                writer.add_scalar("chamfer_loss", avg_chamfer, itr + 1)
                writer.add_scalar("huber_loss", avg_huber, itr + 1)
                writer.add_scalar("cosine_similarity_loss", avg_cosine, itr + 1)
                writer.add_scalar("mae_loss", avg_mae, itr + 1)
                writer.add_scalar("learning_rate", current_lr, itr + 1)

                train_loss_acc.zero_()
                huber_acc.zero_()
                cosine_acc.zero_()
                chamfer_acc.zero_()
                mae_acc.zero_()
                window_steps = 0
                start = time.time()

            if (itr + 1) % args.val_freq == 0:
                model.eval()
                total_val = 0.0
                total_huber = 0.0
                total_cosine = 0.0
                total_chamfer = 0.0
                total_mae = 0.0
                total_samples = 0

                with torch.inference_mode(), torch.cuda.amp.autocast(enabled=use_amp):
                    for inputs, targets in val_dataloader:
                        inputs = move_to_device(inputs, device)
                        targets = targets.to(device, non_blocking=True)
                        outputs = model(inputs)

                        batch_size = len(targets)
                        h_val = huber_loss_func(outputs, targets)
                        m_val = mae_loss_func(outputs, targets)
                        c_val = (
                            cosine_similarity_loss_func(outputs, targets)
                            if args.use_cosine_similarity
                            else zero_scalar
                        )
                        cd_val = chamfer_distance(
                            outputs.view(-1, args.n_vertex, 3),
                            targets.view(-1, args.n_vertex, 3),
                        )
                        comb_val = m_val + 10.0 * h_val

                        total_val += comb_val.item() * batch_size
                        total_huber += h_val.item() * batch_size
                        total_cosine += c_val.item() * batch_size
                        total_chamfer += cd_val.item() * batch_size
                        total_mae += m_val.item() * batch_size
                        total_samples += batch_size

                val_loss = total_val / total_samples
                val_huber = total_huber / total_samples
                val_cosine = total_cosine / total_samples
                val_chamfer = total_chamfer / total_samples
                val_mae = total_mae / total_samples

                print(
                    f"[Val {itr + 1:6d}] Loss: {val_loss:.6f} | Huber: {val_huber:.6f} | "
                    f"Cosine: {val_cosine:.6f} | Chamfer: {val_chamfer:.6f} | MAE: {val_mae:.6f}"
                )
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    torch.save(model.state_dict(), os.path.join(model_save_dir, "best_model.pth"))

                writer.add_scalar("val_loss", val_loss, itr + 1)
                writer.add_scalar("val_huber_loss", val_huber, itr + 1)
                writer.add_scalar("val_cosine_similarity_loss", val_cosine, itr + 1)
                writer.add_scalar("val_chamfer_loss", val_chamfer, itr + 1)
                writer.add_scalar("val_mae_loss", val_mae, itr + 1)
                model.train()

            if (itr + 1) % 1000 == 0:
                torch.save(model.state_dict(), os.path.join(model_save_dir, f"model_iter{itr + 1}.pth"))

        torch.save(model.state_dict(), os.path.join(model_save_dir, "final_model.pth"))

        # Test phase reuses the existing model instance to avoid redundant allocation.
        print("Running inference on test set...")
        test_dataset = PositionShapeDataset(
            info_lists=[x_test_info, y_test_info],
            normalizer=normalizer,
            distributions=distributions,
            info_df=file_df,
            n_vertex=args.n_vertex,
            diseased2healthy=args.diseased2healthy,
            mode="test",
        )
        test_dataloader = DataLoader(
            test_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=use_cuda,
            collate_fn=disease_collate_fn,
        )

        best_ckpt = os.path.join(model_save_dir, "best_model.pth")
        model.load_state_dict(torch.load(best_ckpt, map_location=device))
        model.eval()

        with torch.inference_mode(), torch.cuda.amp.autocast(enabled=use_amp):
            for i, inputs in enumerate(test_dataloader):
                inputs = move_to_device(inputs, device)
                outputs = model(inputs)
                predictions = np.squeeze(outputs.cpu().numpy())
                name = x_test_names[i]

                particles = normalizer.denormalize(predictions)
                txt_path = os.path.join(save_root, f"{name}_{args.domain_name}_predicted.txt")
                np.savetxt(txt_path, particles, fmt="%.6f")

                unaffected_path = os.path.join(args.data_root, "unaffected", name, f"{args.domain_name}_rreg.vtk")
                unaffected_mesh = VtkHelper.poly_reader(unaffected_path).GetOutput()
                reconstructed_mesh = VtkHelper.replace_points_in_vtk_mesh(mesh=unaffected_mesh, new_points=particles)
                vtk_path = os.path.join(save_root, f"{name}_{args.domain_name}_predicted.vtk")
                vs, fs = VtkHelper.decompose_polydata(reconstructed_mesh)
                VtkHelper.legacy_poly_writer(VtkHelper, vs, fs, vtk_path)

    simple_evaluation(args)


if __name__ == "__main__":
    main()
