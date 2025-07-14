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
from src.dataset import disease_collate_fn, PositionShapeDataset
from src.losses import CosineSimilarityLoss, chamfer_distance
from src.models import NerfModels, get_disease_embeddings_config
from src.utils import extract_data_from_df, split_train_test, fixed_seed, PointCloudNormalizer
from src.utils.VtkHelper import VtkHelper

_StructureName = {
    "hip_joint": ["femur", "pelvis"],
    "femur": ["femur"],
    "gluteus_medius_muscle": ["gluteus_medius_muscle"],
}


def move_to_device(inputs, device):
    return {key: value.to(device) for key, value in inputs.items()}


def get_os_prefix():
    return "D:" if os.name == 'nt' else "/Your/NAS/Path/to/Directory/"


def get_parser():
    parser = argparse.ArgumentParser(description="Training script for PointNet Autoencoder")

    # Basic training settings
    parser.add_argument("--n_iteration", type=int, default=31000, help="Number of training iterations")
    parser.add_argument("--batch_size", type=int, default=2, help="Batch size for training")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate for the optimizer")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--val_freq", type=int, default=1000, help="Validation frequency")
    parser.add_argument("--disp_freq", type=int, default=100, help="Display frequency")

    # Directory settings
    parser.add_argument("--data_root", type=str, help="Data root directory")
    parser.add_argument("--info_root", type=str, help="Info root directory")
    parser.add_argument("--fold", type=str, default="fold0", help="K-Fold folder name")
    parser.add_argument("--exp_name", type=str, help="experiment name")

    # Dataset settings
    parser.add_argument("--domain_name", type=str, default="gluteus_medius_muscle", help="Name of the structure")
    parser.add_argument("--n_structure", type=int, default=1, help="Number of structures in an entity")
    parser.add_argument("--n_vertex", type=int, default=8192, help="Number of particles for each structure")
    parser.add_argument("--norm", action="store_true", help="Whether to preprocess the point cloud data")
    parser.add_argument("--augment", action="store_true", help="Whether to apply data augmentations")
    parser.add_argument("--valid_ratio", type=float, default=0.05, help="Validation ratio for the dataset")
    parser.add_argument("--diseased2healthy", action="store_true", help="Whether to convert diseased to healthy")
    parser.add_argument("--grading_diff", action="store_true", help="Whether to use grading difference as input")

    # Model settings
    parser.add_argument("--embedding_dim", type=int, default=32, help="Dimension of the latent embedding")
    parser.add_argument("--bn", action="store_true", help="Whether to use batch normalization")
    parser.add_argument("--dropout", type=float, default=0., help="Dropout rate for the network")
    parser.add_argument("--inr_model", type=str, default="vanilla_mlp", help="INR model name")
    # parser.add_argument("--ae_model", type=str, default="ae_hierarchy", choices=["ae_regular", "ae_hierarchy"])

    # Loss settings
    parser.add_argument("--use_cosine_similarity", action="store_true", help="Whether to use cosine similarity loss")
    parser.add_argument("--alpha", type=float, default=.1, help="Alpha for the cosine similarity function")
    parser.add_argument("--beta", type=float, default=.0, help="Beta for the Huber loss function")
    parser.add_argument("--gamma", type=float, default=.1, help="Gamma for the Chamfer loss function")
    parser.add_argument("--delta", type=float, default=.1, help="Delta for the MAE loss function")

    # Debug & misc
    parser.add_argument("--debug", action="store_true", help="Whether to run in debug mode for testing")

    return parser


def main():
    device = torch.device("cuda")

    args = get_parser().parse_args()
    init_vars = ["sex", "age", "height", "weight", "side", "kl", "crowe", "kl_diff", "crowe_diff", "disease_cat"]
    view_vars = ["vertex_id"]
    # init_vars = []
    # view_vars = []

    train_names = np.loadtxt(os.path.join(args.info_root, f"{args.domain_name}_{args.fold}_train.txt"), dtype=str)
    test_names = np.loadtxt(os.path.join(args.info_root, f"{args.domain_name}_{args.fold}_test.txt"), dtype=str)
    file_df = pd.read_excel(os.path.join(args.info_root, f"{args.domain_name}_{args.fold}.xlsx"), sheet_name=0,
                            index_col=0)

    # Get shape pairs for all cases, including those gt
    shape_pairs = extract_data_from_df(file_df=file_df,
                                       domain_name=args.domain_name,
                                       fold=args.fold,
                                       data_root=args.data_root,
                                       train_names=train_names.tolist(),
                                       test_names=test_names.tolist())
    x_train_info, y_train_info, x_test_info, y_test_info, x_test_names = split_train_test(shape_pairs=shape_pairs,
                                                                                          train_names=train_names,
                                                                                          test_names=test_names)

    n_patient = len(x_train_info) + len(x_test_info)

    model_save_dir = os.path.join(args.info_root, "trained_models", f"{args.exp_name}", f"{args.inr_model}_model")
    os.makedirs(model_save_dir, exist_ok=True)
    save_root = os.path.join(args.info_root, "outputs", args.exp_name, f"reconstructed_shape_{args.inr_model}")
    os.makedirs(save_root, exist_ok=True)

    # Split the training and validation set
    train_size = int((1 - args.valid_ratio) * n_patient)
    val_size = n_patient - train_size
    print(f"Training case: {train_size}; val case: {val_size}; test case: {len(x_test_info)}")
    normalizer = PointCloudNormalizer()

    with fixed_seed(args.seed, strict=False):
        # Split the dataset
        val_mesh_ids = random.sample(range(len(x_train_info)), val_size)
        train_mesh_ids = np.array([i for i in range(len(x_train_info)) if i not in val_mesh_ids])

        train_dataset = PositionShapeDataset(
            info_lists=[x_train_info[train_mesh_ids], y_train_info[train_mesh_ids]],
            info_df=file_df,
            normalizer=normalizer,
            inner_shuffle=True,
            n_vertex=args.n_vertex,
            diseased2healthy=args.diseased2healthy,
            mode="train"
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
            mode="val"
        )

        # Create data loaders
        train_dataloader = DataLoader(train_dataset,
                                      batch_size=args.batch_size,
                                      collate_fn=disease_collate_fn,
                                      num_workers=4,
                                      shuffle=True)
        val_dataloader = DataLoader(val_dataset,
                                    batch_size=args.batch_size,
                                    collate_fn=disease_collate_fn,
                                    num_workers=4)

        print(f"\nAll data loaded.")

        embeddings_config = get_disease_embeddings_config(n_patient=n_patient, n_vertex=args.n_vertex)
        if args.grading_diff:
            embeddings_config["kl_diff"] = 5
            embeddings_config["crowe_diff"] = 4
        embeddings_config = {key: value for key, value in embeddings_config.items() if key in init_vars + view_vars}
        print(f"Embeddings config: {embeddings_config.keys()}")

        # Create the model
        model = NerfModels[args.inr_model](
            embeddings_config=embeddings_config,
            init_vars=init_vars,
            view_vars=view_vars,
            embedding_dim=args.embedding_dim,
            use_instance_norm=args.bn,
            dropout=args.dropout,
            device=device,
            w=256,
        )
        model = model.to(device)

        # setup optimizers
        optimizer = torch.optim.AdamW(model.parameters(),
                                      lr=args.lr)

        # criterion = nn.MSELoss()
        chamfer_loss_func = chamfer_distance
        huber_loss_func = nn.HuberLoss(reduction="mean")
        mae_loss_func = nn.L1Loss(reduction="mean")
        cosine_similarity_loss_func = CosineSimilarityLoss(reduction="mean")

        # Define the scheduler
        T_0 = 1000  # Number of iterations after which learning rate is restarted. Adjust as necessary.
        T_mult = 2  # Multiply T_0 by this factor after each restart. Adjust as necessary.
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0, T_mult)

        # Tensorboard writer
        writer_dir = os.path.join("runs", args.exp_name, f"{args.n_vertex}_{args.domain_name}_{args.fold}",
                                  args.inr_model)
        writer = SummaryWriter(writer_dir)

        # Initialize variables
        total_iter = args.n_iteration  # Set this to the number of iterations you want to train for
        n_iter = len(train_dataloader)
        n_epoch = np.ceil(total_iter / n_iter).astype(np.int32)
        epoch = 1
        train_loss = 0
        batch_huber_loss = 0
        batch_cosine_similarity_loss = 0
        batch_chamfer_loss = 0
        batch_mae_loss = 0
        best_val_loss = np.inf
        train_iter = iter(train_dataloader)

        print(f"Epoch: {epoch}/{n_epoch}")

        model.train()
        start = time.time()

        for itr in range(total_iter):
            try:
                inputs, targets = next(train_iter)
            except:  # If all data is loaded, back to the first
                epoch += 1
                print(f"Epoch: {epoch}/{n_epoch}")
                train_iter = iter(train_dataloader)
                inputs, targets = next(train_iter)

            inputs = move_to_device(inputs, device)  # Dict[feature_name, Tensor(B * N_vertex, 1)]
            targets = targets.to(device)  # B * N_vertex x 3

            # summary(model, input_data=[inputs])
            outputs = model(inputs)  # B * N_vertex x 3
            huber_value = huber_loss_func(outputs, targets) * args.beta
            cosine_value = cosine_similarity_loss_func(outputs, targets) * args.alpha \
                if args.use_cosine_similarity else torch.tensor(0.0).to(device)
            mae_value = mae_loss_func(outputs, targets) * args.delta

            # reshape the outputs and labels to B x N_vertex x 3
            reshaped_outputs = outputs.view(-1, args.n_vertex, 3)
            reshaped_targets = targets.view(-1, args.n_vertex, 3)
            chamfer_value = chamfer_loss_func(reshaped_outputs, reshaped_targets) * args.gamma

            combined_loss = chamfer_value + cosine_value + huber_value + mae_value

            optimizer.zero_grad()
            combined_loss.backward()
            optimizer.step()

            train_loss += combined_loss.item()
            batch_huber_loss += huber_value.item()
            batch_cosine_similarity_loss += cosine_value.item()
            batch_chamfer_loss += chamfer_value.item()
            batch_mae_loss += mae_value.item()

            current_lr = scheduler.get_last_lr()
            scheduler.step()

            # Print to console
            if (itr + 1) % args.disp_freq == 0:
                end = time.time()
                if itr > 0:
                    factor = args.disp_freq + 1
                    train_loss /= factor
                    batch_huber_loss /= factor
                    batch_cosine_similarity_loss /= factor
                    batch_chamfer_loss /= factor

                print(f"[Epoch {epoch:2d}] "
                      f"[Iter {itr + 1:6d}/{total_iter:6d}] "
                      f"LR: {current_lr[-1]:.6f} | "
                      f"Training Loss: {train_loss:.6f} | "
                      f"Chamfer Loss: {batch_chamfer_loss:.6f} | "
                      f"Huber Loss: {batch_huber_loss:.6f} | "
                      f"Mae Loss: {batch_mae_loss:.6f} |"
                      f"Cosine Similarity Loss: {batch_cosine_similarity_loss:.6f} | "
                      f"Time Cost: {end - start:.6f}s")

                writer.add_scalar('train_loss', train_loss, itr + 1)
                writer.add_scalar('chamfer_loss', batch_chamfer_loss, itr + 1)
                writer.add_scalar('huber_loss', batch_huber_loss, itr + 1)
                writer.add_scalar('cosine_similarity_loss', batch_cosine_similarity_loss, itr + 1)
                writer.add_scalar('mae_loss', batch_mae_loss, itr + 1)
                writer.add_scalar('learning_rate', current_lr[-1], itr + 1)

                train_loss = 0
                batch_huber_loss = 0
                batch_cosine_similarity_loss = 0
                batch_chamfer_loss = 0
                batch_mae_loss = 0

                start = time.time()

            # Validation phase
            if (itr + 1) % args.val_freq == 0:
                if itr < 1:
                    continue
                print("\nValidation")

                # Switch model to evaluation mode
                model.eval()

                total_val_loss = 0
                total_huber_loss = 0
                total_cosine_similarity_loss = 0
                total_chamfer_loss = 0
                total_mae_loss = 0
                total_samples = 0

                with torch.no_grad():  # Disable gradient calculations
                    for batch in val_dataloader:
                        inputs, targets = batch
                        inputs = move_to_device(inputs, device)
                        targets = targets.to(device)

                        outputs = model(inputs)
                        tmp_huber_value = huber_loss_func(outputs, targets)
                        tmp_mae_value = mae_loss_func(outputs, targets)
                        tmp_cosine_value = cosine_similarity_loss_func(outputs, targets) \
                            if args.use_cosine_similarity else torch.tensor(0.0).to(device)
                        reshaped_outputs = outputs.view(-1, args.n_vertex, 3)
                        reshaped_targets = targets.view(-1, args.n_vertex, 3)
                        tmp_chamfer_value = chamfer_loss_func(reshaped_outputs, reshaped_targets)
                        tmp_combined_loss = tmp_mae_value + 10 * tmp_huber_value

                        total_huber_loss += tmp_huber_value.item() * len(targets)
                        total_cosine_similarity_loss += tmp_cosine_value.item() * len(targets)
                        total_val_loss += tmp_combined_loss.item() * len(
                            targets)  # Multiply by batch size to get total loss
                        total_chamfer_loss += tmp_chamfer_value.item() * len(targets)
                        total_mae_loss += tmp_mae_value.item() * len(targets)
                        total_samples += len(targets)

                val_combined_loss = total_val_loss / total_samples
                val_huber_loss = total_huber_loss / total_samples
                val_cosine_similarity_loss = total_cosine_similarity_loss / total_samples
                val_chamfer_loss = total_chamfer_loss / total_samples
                val_mae_loss = total_mae_loss / total_samples

                print(f"Validation Loss: {np.round(val_combined_loss, 6)} | "
                      f"Huber Loss: {np.round(val_huber_loss, 6)} | "
                      f"Cosine Similarity Loss: {np.round(val_cosine_similarity_loss, 6)} |",
                      f"Chamfer Loss: {np.round(val_chamfer_loss, 6)} |",
                      f"Mae Loss: {np.round(val_mae_loss, 6)}")

                if best_val_loss > val_combined_loss:
                    best_val_loss = val_combined_loss
                    torch.save(model.state_dict(), os.path.join(model_save_dir, 'best_model.pth'))

                writer.add_scalar('val_loss', val_combined_loss, itr + 1)
                writer.add_scalar('val_huber_loss', val_huber_loss, itr + 1)
                writer.add_scalar('val_cosine_similarity_loss', val_cosine_similarity_loss, itr + 1)
                writer.add_scalar('val_chamfer_loss', val_chamfer_loss, itr + 1)
                writer.add_scalar('val_mae_loss', val_mae_loss, itr + 1)

                model.train()

            if (itr + 1) % 1000 == 0:
                torch.save(model.state_dict(), os.path.join(model_save_dir, 'model_iter{}.pth'.format(itr + 1)))
        torch.save(model.state_dict(), os.path.join(model_save_dir, 'final_model.pth'))

        # Test phase
        print("Testing\n")
        dataset = PositionShapeDataset(
            info_lists=[x_test_info, y_test_info],
            normalizer=normalizer,
            distributions=distributions,
            info_df=file_df,
            diseased2healthy=args.diseased2healthy,
            mode="test",
        )
        test_dataloader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=4, collate_fn=disease_collate_fn)

        model = NerfModels[args.inr_model](
            embeddings_config=embeddings_config,
            init_vars=init_vars,
            view_vars=view_vars,
            embedding_dim=args.embedding_dim,
            use_instance_norm=args.bn,
            dropout=args.dropout,
            device=device,
            w=256,
        )
        model.load_state_dict(torch.load(os.path.join(model_save_dir, 'best_model.pth')))
        model.to(device)

        model.eval()
        # Loop over each batch in the test loader
        for i, inputs in enumerate(test_dataloader):
            inputs = move_to_device(inputs, device)
            # No need to track gradients since we're not updating parameters during evaluation
            with torch.no_grad():
                # Forward pass
                outputs = model(inputs)  # N_vertex x 3
            # Append the outputs (predictions) to the list
            predictions = np.squeeze(outputs.cpu().numpy())
            name = x_test_names[i]
            print(f"{name} predicted")

            # denormalize the particles
            particles = normalizer.denormalize(predictions)
            save_path = os.path.join(save_root, f"{name}_{args.domain_name}_predicted.txt")
            with open(save_path, 'w') as f:
                np.savetxt(f, particles, fmt='%.6f')

            # read the unaffected mesh
            unaffected_mesh_path = os.path.join(args.data_root, "unaffected", name, f"{args.domain_name}_rreg.vtk")
            unaffected_mesh = VtkHelper.poly_reader(unaffected_mesh_path).GetOutput()

            # replace the points in the unaffected mesh with the predicted points
            reconstructed_mesh = VtkHelper.replace_points_in_vtk_mesh(mesh=unaffected_mesh, new_points=particles)
            save_path = os.path.join(save_root, f"{name}_{args.domain_name}_predicted.vtk")
            vs, fs = VtkHelper.decompose_polydata(reconstructed_mesh)
            VtkHelper.legacy_poly_writer(VtkHelper, vs, fs, save_path)

    simple_evaluation(args)


if __name__ == '__main__':
    main()
