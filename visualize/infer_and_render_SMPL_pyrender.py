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

# headless 서버에서 필요할 수 있음
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")


# -----------------------------
# helpers
# -----------------------------
def make_infer_out_dir(outdir: str, input_text: str) -> str:
    now = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    text = input_text.strip().replace(" ", "_")
    text = re.sub(r"[^\w가-힣_-]", "", text)
    text = text[:50]
    folder_name = f"{now}-{text}"
    return os.path.join(outdir, folder_name)


# -----------------------------
# SMPL mesh (vertices) via SMPLify + pyrender GIF
# -----------------------------
def smplify_to_vertices_and_faces(motion_T223: np.ndarray, device: str = "cuda:0"):
    """
    motion_T223: (T,22,3)
    return:
      vertices: torch.Tensor, shape (1, V, 3, T)  (render_final.py와 동일 형태)
      faces: np.ndarray (F,3)
    """
    # render_final.py에서 쓰는 모듈 그대로 사용
    from visualize.simplify_loc2rot import joints2smpl
    from models.rotation2xyz import Rotation2xyz

    frames, njoints, nfeats = motion_T223.shape
    assert njoints == 22 and nfeats == 3, f"Expected (T,22,3), got {motion_T223.shape}"

    # render_final.simple_render와 동일하게 height offset 적용(바닥 정렬)
    motions = motion_T223.copy()
    mins = motions.min(axis=0).min(axis=0)
    height_offset = mins[1]
    motions[:, :, 1] -= height_offset

    j2s = joints2smpl(num_frames=frames, device_id=0, cuda=True)
    rot2xyz = Rotation2xyz(device=torch.device(device))
    faces = rot2xyz.smpl_model.faces

    print("[smpl_viz] Running SMPLify (joints2smpl)...")
    motion_tensor, _opt_dict = j2s.joint2smpl(motions)  # [T,22,3] -> rot6d/params 텐서로 변환됨(내부 구현)

    # rot2xyz -> vertices
    with torch.no_grad():
        vertices = rot2xyz(
            torch.tensor(motion_tensor).clone(),
            mask=None,
            pose_rep="rot6d",
            translation=True,
            glob=True,
            jointstype="vertices",
            vertstrans=True
        )

    # vertices shape: (1, V, 3, T) (render_final 기준)
    return vertices, faces


def pyrender_smpl_mesh_gif(
    vertices: torch.Tensor,
    faces: np.ndarray,
    out_gif: str,
    fps: int = 20,
    img_size: int = 960,
):
    """
    vertices: torch.Tensor (1,V,3,T) or np.ndarray 동일 shape
    faces: (F,3)
    """
    import pyrender
    import trimesh
    import imageio

    if isinstance(vertices, torch.Tensor):
        v = vertices.detach().cpu().numpy()
    else:
        v = vertices

    if v.ndim != 4 or v.shape[0] != 1 or v.shape[2] != 3:
        raise ValueError(f"Expected vertices shape (1,V,3,T), got {v.shape}")

    T = v.shape[3]

    scene = pyrender.Scene(bg_color=[1, 1, 1, 1], ambient_light=[0.35, 0.35, 0.35])

    # 카메라(고정) - 대략 정면
    camera = pyrender.PerspectiveCamera(yfov=np.pi / 3.0)
    cam_pose = np.eye(4, dtype=np.float32)
    cam_pose[:3, 3] = np.array([0.0, 1.2, 3.2], dtype=np.float32)
    scene.add(camera, pose=cam_pose)

    # 조명
    light = pyrender.DirectionalLight(color=[1, 1, 1], intensity=2.5)
    scene.add(light, pose=cam_pose)

    renderer = pyrender.OffscreenRenderer(viewport_width=img_size, viewport_height=img_size)

    frames = []
    mesh_node = None

    for t in range(T):
        verts_t = v[0, :, :, t]  # (V,3)

        tm = trimesh.Trimesh(vertices=verts_t, faces=faces, process=False)
        pr_mesh = pyrender.Mesh.from_trimesh(tm, smooth=True)

        if mesh_node is None:
            mesh_node = scene.add(pr_mesh, pose=np.eye(4, dtype=np.float32))
        else:
            scene.remove_node(mesh_node)
            mesh_node = scene.add(pr_mesh, pose=np.eye(4, dtype=np.float32))

        color, _ = renderer.render(scene)
        frames.append(color)

    renderer.delete()
    os.makedirs(os.path.dirname(out_gif), exist_ok=True)

    # imageio/pillow 버전에 따라 fps 인자가 깨질 수 있어 duration(ms)로 고정
    imageio.mimsave(out_gif, frames, duration=int(1000 / fps))


def main():
    parser = argparse.ArgumentParser(
        description="ParCo inference + render_final(SMPL gif) + pyrender(SMPL mesh gif) one-shot",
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

    # render_final (SMPL gif) options
    parser.add_argument("--render-smpl", action="store_true",
                        help="Run visualize/render_final.simple_render (rendered_motion/motion.gif)")
    parser.add_argument("--skip-smpl", action="store_true",
                        help="Skip SMPL render even if --render-smpl is set")

    # pyrender (SMPL mesh gif) options
    parser.add_argument("--render-pyrender", action="store_true",
                        help="Render SMPL mesh with pyrender (smpl_viz.gif)")
    parser.add_argument("--skip-pyrender", action="store_true",
                        help="Skip pyrender SMPL mesh render even if --render-pyrender is set")
    parser.add_argument("--pyrender-fps", type=int, default=20)
    parser.add_argument("--pyrender-size", type=int, default=960)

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
        from dataset.dataset_VQ_bodypart import parts2whole

        clip_text = [args_cli.input_text]
        text = clip.tokenize(clip_text, truncate=True).cuda()
        feat_clip_text = clip_model.encode_text(text).float()

        index_motion = ParCo_transformer.sample(feat_clip_text[0:1], True)
        parts_pred_pose = ParCo_vqvae.forward_decoder(index_motion)
        pred_pose = parts2whole(parts_pred_pose)
        pred_pose_np = pred_pose.detach().cpu().numpy()  # (1,T,263)

        mean = torch.from_numpy(
            np.load("./checkpoints/t2m/VQVAEV3_CB1024_CMT_H1024_NRES3/meta/mean.npy")
        ).cuda()
        std = torch.from_numpy(
            np.load("./checkpoints/t2m/VQVAEV3_CB1024_CMT_H1024_NRES3/meta/std.npy")
        ).cuda()

        pred_xyz = recover_from_ric((pred_pose * std + mean).float(), 22)
        pred_xyz_np = pred_xyz.detach().cpu().numpy()  # (1,T,22,3)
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
        # testset 모드는 여러 개 npy가 생기므로, 자동 렌더는 여기선 생략

    # ---- post steps that need motion.npy ----
    if motion_npy_path is None or (not os.path.isfile(motion_npy_path)):
        print("motion.npy not found; skip SMPL/pyrender steps.")
        print("All done. Output dir:", infer_out_dir)
        return

    motions = np.load(motion_npy_path)  # (1,T,22,3) expected
    if motions.ndim == 4 and motions.shape[0] == 1:
        m_T223 = motions[0]
    elif motions.ndim == 3 and motions.shape[1:] == (22, 3):
        m_T223 = motions
    else:
        raise ValueError(f"Unexpected motion.npy shape: {motions.shape}")

    # 1) render_final (SMPL) -> rendered_motion/motion.gif
    do_smpl = (args_cli.render_smpl and (not args_cli.skip_smpl))
    if do_smpl:
        print("[SMPL render] Start visualize.render_final.simple_render on:", motion_npy_path)
        import visualize.render_final as render_final
        render_final.simple_render(m_T223, motion_npy_path)
        print("[SMPL render] Done. Check:", os.path.join(infer_out_dir, "rendered_motion", "motion.gif"))

    # 2) pyrender SMPL mesh -> smpl_viz.gif
    do_py = (args_cli.render_pyrender and (not args_cli.skip_pyrender))
    if do_py:
        smpl_cache = os.path.join(infer_out_dir, "smpl_vertices.pt")
        if os.path.isfile(smpl_cache):
            print("[smpl_viz] Load cached vertices:", smpl_cache)
            pack = torch.load(smpl_cache, map_location="cpu")
            vertices = pack["vertices"]
            faces = pack["faces"]
        else:
            vertices, faces = smplify_to_vertices_and_faces(m_T223, device="cuda:0")
            torch.save({"vertices": vertices.detach().cpu(), "faces": faces}, smpl_cache)
            print("[smpl_viz] Cached vertices saved:", smpl_cache)

        out_gif = os.path.join(infer_out_dir, "smpl_viz.gif")
        print("[smpl_viz] Start pyrender SMPL mesh gif:", out_gif)
        pyrender_smpl_mesh_gif(
            vertices=vertices,
            faces=faces,
            out_gif=out_gif,
            fps=args_cli.pyrender_fps,
            img_size=args_cli.pyrender_size,
        )
        print("[smpl_viz] Done.")

    print("All done. Output dir:", infer_out_dir)


if __name__ == "__main__":
    main()
