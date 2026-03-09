#!/usr/bin/env python3
import os
import json
import re
import datetime
import argparse
import warnings
warnings.filterwarnings("ignore")

import torch
import numpy as np
from torch.utils.tensorboard import SummaryWriter
import clip

from dataset import dataset_TM_eval_bodypart
import models.vqvae_bodypart as vqvae_bodypart
import models.t2m_trans_bodypart as trans_bodypart

from options.get_eval_option import get_opt
from models.evaluator_wrapper import EvaluatorModelWrapper

import utils.utils_model as utils_model
import utils.eval_bodypart as eval_bodypart
from utils.word_vectorizer import WordVectorizer
from utils.misc import EasyDict
from utils.motion_process import recover_from_ric
import visualize.plot_3d_global as plot_3d


def make_infer_out_dir(outdir: str, input_text: str) -> str:
    now = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    text = input_text.strip().replace(" ", "_")
    text = re.sub(r"[^\w가-힣_-]", "", text)
    text = text[:50]
    folder_name = f"{now}-{text}"
    return os.path.join(outdir, folder_name)


def main():
    parser = argparse.ArgumentParser(
        description="ParCo inference + render_final (one-shot)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--eval-exp-dir", type=str, required=True,
                        help="Experiment directory storing trained transformer")
    parser.add_argument("--select-ckpt", type=str, required=True,
                        help="Select ckpt: [last, fid, div, top1, matching]")
    parser.add_argument("--infer-mode", type=str, required=True,
                        help="Infer mode: [testset, userinput]")
    parser.add_argument("--input-text", type=str, default="",
                        help="Text for generating motion (needed for userinput)")
    parser.add_argument("--fixed-seed", action="store_true",
                        help="Use same seed used in training")
    parser.add_argument("--skip-path-check", action="store_true",
                        help="Skip check of path consistency")

    # render options
    parser.add_argument("--render", action="store_true",
                        help="Also run SMPLify render (render_final) after inference")
    parser.add_argument("--no-render", action="store_true",
                        help="Disable render even if --render was set elsewhere")
    parser.add_argument("--device-id", type=int, default=0,
                        help="GPU device id used inside render_final (kept for compatibility)")

    args_cli = parser.parse_args()

    assert args_cli.select_ckpt in ["last", "fid", "div", "top1", "matching"]
    assert args_cli.infer_mode in ["testset", "userinput"]

    eval_exp_dir = args_cli.eval_exp_dir
    select_ckpt = args_cli.select_ckpt
    infer_mode = args_cli.infer_mode
    fixed_seed = args_cli.fixed_seed
    skip_path_check = args_cli.skip_path_check

    trans_config_path = os.path.join(eval_exp_dir, "train_config.json")
    if select_ckpt == "last":
        trans_ckpt_path = os.path.join(eval_exp_dir, f"net_{select_ckpt}.pth")
    else:
        trans_ckpt_path = os.path.join(eval_exp_dir, f"net_best_{select_ckpt}.pth")

    with open(trans_config_path, "r") as f:
        trans_config_dict = json.load(f)
    args = EasyDict(trans_config_dict)
    vqvae_train_args = EasyDict(args.vqvae_train_args)

    if fixed_seed:
        torch.manual_seed(args.seed)
        args_cli.seed = args.seed
    else:
        random_seed = torch.randint(0, 256, [])
        args_cli.seed = int(random_seed)
        print("random_seed:", random_seed)
        torch.manual_seed(random_seed)

    if skip_path_check:
        print("\nSkip check of path consistency\n")
    else:
        print("\nChecking path consistency...\n")
        print(eval_exp_dir)
        print(args.run_dir)
        assert os.path.samefile(eval_exp_dir, args.run_dir)

    # output dir
    outdir_root = "output/visualize"
    os.makedirs(outdir_root, exist_ok=True)
    infer_out_dir = make_infer_out_dir(outdir_root, args_cli.input_text if infer_mode == "userinput" else "testset")
    print("Creating output directory:", infer_out_dir)
    os.makedirs(infer_out_dir, exist_ok=False)

    # logger
    args_cli.trans_training_config = trans_config_dict
    args_cli.infer_out_dir = infer_out_dir
    logger = utils_model.get_logger(infer_out_dir)
    writer = SummaryWriter(infer_out_dir)
    logger.info(json.dumps(vars(args_cli), indent=4, sort_keys=True))

    # save config
    args_save_path = os.path.join(infer_out_dir, "infer_config.json")
    with open(args_save_path, "wt") as f:
        json.dump(vars(args_cli), f, indent=4)

    # load clip
    clip_model, _ = clip.load("ViT-B/32", device=torch.device("cuda"), jit=False)
    clip.model.convert_weights(clip_model)
    clip_model.eval()
    for p in clip_model.parameters():
        p.requires_grad = False

    # build vqvae
    print("constructing vqvae")
    ParCo_vqvae = vqvae_bodypart.HumanVQVAEBodyPart(
        vqvae_train_args,
        vqvae_train_args["vqvae_arch_cfg"]["parts_code_nb"],
        vqvae_train_args["vqvae_arch_cfg"]["parts_code_dim"],
        vqvae_train_args["vqvae_arch_cfg"]["parts_output_dim"],
        vqvae_train_args["vqvae_arch_cfg"]["parts_hidden_dim"],
        vqvae_train_args["down_t"],
        vqvae_train_args["stride_t"],
        vqvae_train_args["depth"],
        vqvae_train_args["dilation_growth_rate"],
        vqvae_train_args["vq_act"],
        vqvae_train_args["vq_norm"],
    )
    print(f"loading checkpoint from {args.vqvae_ckpt_path}")
    ckpt = torch.load(args.vqvae_ckpt_path, map_location="cpu")
    ParCo_vqvae.load_state_dict(ckpt["net"], strict=True)
    ParCo_vqvae.eval()
    ParCo_vqvae.cuda()

    # build transformer
    ParCo_transformer = trans_bodypart.TransformerFuseHiddenDim(
        clip_dim=args.clip_dim,
        block_size=args.block_size,
        num_layers=args.num_layers,
        n_head=args.n_head_gpt,
        drop_out_rate=args.drop_out_rate,
        fc_rate=args.ff_rate,
        use_fuse=args.use_fuse,
        fuse_ver=args.fuse_ver,
        alpha=args.alpha,
        parts_code_nb=args.trans_arch_cfg["parts_code_nb"],
        parts_embed_dim=args.trans_arch_cfg["parts_embed_dim"],
        num_mlp_layers=args.trans_arch_cfg["num_mlp_layers"],
        fusev2_sub_mlp_out_features=args.trans_arch_cfg["fusev2_sub_mlp_out_features"],
        fusev2_sub_mlp_num_layers=args.trans_arch_cfg["fusev2_sub_mlp_num_layers"],
        fusev2_head_mlp_num_layers=args.trans_arch_cfg["fusev2_head_mlp_num_layers"],
    )
    print(f"loading transformer checkpoint from {trans_ckpt_path}")
    ckpt = torch.load(trans_ckpt_path, map_location="cpu")
    ParCo_transformer.load_state_dict(ckpt["trans"], strict=True)
    ParCo_transformer.train()
    ParCo_transformer.cuda()
    print("Done")

    motion_npy_path = None

    if infer_mode == "userinput":
        print("Start inference given user input text...")
        from dataset.dataset_VQ_bodypart import parts2whole  # whole2parts unused here

        clip_text = [args_cli.input_text]
        text = clip.tokenize(clip_text, truncate=True).cuda()
        feat_clip_text = clip_model.encode_text(text).float()

        index_motion = ParCo_transformer.sample(feat_clip_text[0:1], True)
        parts_pred_pose = ParCo_vqvae.forward_decoder(index_motion)
        pred_pose = parts2whole(parts_pred_pose)
        pred_pose_np = pred_pose.detach().cpu().numpy()  # (1, T, 263)

        mean = torch.from_numpy(
            np.load("./checkpoints/t2m/VQVAEV3_CB1024_CMT_H1024_NRES3/meta/mean.npy")
        ).cuda()
        std = torch.from_numpy(
            np.load("./checkpoints/t2m/VQVAEV3_CB1024_CMT_H1024_NRES3/meta/std.npy")
        ).cuda()

        pred_xyz = recover_from_ric((pred_pose * std + mean).float(), 22)
        pred_xyz_np = pred_xyz.detach().cpu().numpy()  # (1, T, 22, 3)
        xyz = pred_xyz.reshape(1, -1, 22, 3)

        np.save(os.path.join(infer_out_dir, "pred_pose_263.npy"), pred_pose_np)
        print("Saved pred_pose_263.npy:", pred_pose_np.shape)
        np.save(os.path.join(infer_out_dir, "pred_xyz_22.npy"), pred_xyz_np)
        print("Saved pred_xyz_22.npy:", pred_xyz_np.shape)

        motion_npy_path = os.path.join(infer_out_dir, "motion.npy")
        gif_save_path = os.path.join(infer_out_dir, "skeleton_viz.gif")
        np.save(motion_npy_path, xyz.detach().cpu().numpy())
        _ = plot_3d.draw_to_batch(xyz.detach().cpu().numpy(), clip_text, [gif_save_path])
        logger.info("Inference Done!")

    else:
        print("Start inference on text dataset ...")
        w_vectorizer = WordVectorizer("./glove", "our_vab")
        val_loader = dataset_TM_eval_bodypart.DATALoader(args.dataname, True, 32, w_vectorizer)
        dataset_opt_path = (
            "checkpoints/kit/Comp_v6_KLD005/opt.txt"
            if args.dataname == "kit"
            else "checkpoints/t2m/Comp_v6_KLD005/opt.txt"
        )
        wrapper_opt = get_opt(dataset_opt_path, torch.device("cuda"))
        eval_wrapper = EvaluatorModelWrapper(wrapper_opt)

        eval_bodypart.evaluation_transformer_test_batch(
            infer_out_dir, val_loader, ParCo_vqvae, ParCo_transformer,
            logger, writer, 0,
            best_fid=1000, best_iter=0, best_div=100,
            best_top1=0, best_top2=0, best_top3=0,
            best_matching=100, best_multi=0,
            clip_model=clip_model, eval_wrapper=eval_wrapper,
            draw=False, savegif=False, save=False, savenpy=True,
            mmod_gen_times=1, skip_mmod=True
        )
        logger.info("Inference Done!")
        # NOTE: testset mode는 여러 샘플 저장이라 여기서 자동 render는 생략(원하면 확장 가능)

    # render step
    do_render = (args_cli.render and (not args_cli.no_render))
    if do_render:
        if motion_npy_path is None or (not os.path.isfile(motion_npy_path)):
            print("[Render] motion.npy not found; skip render.")
        else:
            print("[Render] Start SMPLify render_final on:", motion_npy_path)
            # render_final은 import 시 EGL 관련 env 설정을 하므로 여기서 import
            import visualize.render_final as render_final  # noqa
            motions = np.load(motion_npy_path)  # (1, T, 22, 3)
            render_final.simple_render(motions[0], motion_npy_path)
            print("[Render] Done. Check:", os.path.join(infer_out_dir, "rendered_motion"))

    print("All done. Output dir:", infer_out_dir)


if __name__ == "__main__":
    main()
