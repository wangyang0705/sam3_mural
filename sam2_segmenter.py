# sam2_segmenter.py

import os
import sys
from typing import Callable, Optional

import numpy as np
import cv2
import torch
import torchvision.transforms as T

current_dir = os.path.dirname(os.path.abspath(__file__))

# 保证 sam2 可以被 import
sam2_path = current_dir
if sam2_path not in sys.path:
    sys.path.insert(0, sam2_path)

try:
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    SAM2_AVAILABLE = True
    print("✓ SAM2 成功导入")
except ImportError as e:
    print(f"✗ 无法导入 SAM2: {e}")
    SAM2_AVAILABLE = False


# ====== 与训练代码对齐的预处理 ======

def build_preprocess_img(size: int = 1024):
    """
    与训练脚本保持一致：
    - HWC uint8 → PIL
    - Resize 到 (size, size)
    - ToTensor
    - Normalize (ImageNet)
    """
    return T.Compose([
        T.ToPILImage(),
        T.Resize((size, size)),
        T.ToTensor(),   # /255, CHW
        T.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])


preprocess_image = build_preprocess_img(1024)


def preprocess_image_np_to_tensor(img_np: np.ndarray, device: torch.device):
    """
    和训练一样，只是把 .cuda() 替换成 to(device)，兼容 CPU/GPU。
    """
    img_tensor = preprocess_image(img_np)          # 3x1024x1024
    return img_tensor.unsqueeze(0).to(device)      # 1x3x1024x1024


class SAM2MuralSegmenter:
    """使用 SAM2 进行壁画病害分割 + 滑窗自动分割"""

    def __init__(self, model_type: str = "large",
                 finetuned_weights: Optional[str] = None):
        self.model = None
        self.predictor: Optional[SAM2ImagePredictor] = None
        self.model_type = model_type
        self.is_loaded = False

        self.model_configs = {
            "large": {
                "config_file": "sam2.1_hiera_l.yaml",
                "checkpoint": "sam2.1_hiera_l.pt",
                "model_name": "SAM2.1-Hiera-L"
            }
        }

        # 首先加载训练得到的微调权重，如果没有，再使用sam2预训练权重
        if finetuned_weights is None:
            self.finetuned_weights = os.path.join(
                current_dir, "mural_dataset", "trained_sam2_model_best.pth"
            )
        else:
            self.finetuned_weights = finetuned_weights

    # ---------- 路径查找 ----------

    def find_config_path(self, config_file):
        possible_paths = [
            os.path.join(sam2_path, "sam2", "configs", "sam2.1", config_file),
            os.path.join(sam2_path, "sam2", "configs", "sam2", config_file),
            os.path.join(sam2_path, "configs", "sam2.1", config_file),
            os.path.join(sam2_path, "configs", "sam2", config_file),
            os.path.join(sam2_path, "configs", config_file),
            os.path.join(sam2_path, config_file),
        ]
        for path in possible_paths:
            if os.path.exists(path):
                print(f"找到配置文件: {path}")
                return path
        print(f"未找到配置文件: {config_file}")
        return None

    def find_checkpoint_path(self, checkpoint_file):
        possible_paths = [
            os.path.join(sam2_path, "checkpoints", checkpoint_file),
            os.path.join(sam2_path, "weights", checkpoint_file),
            os.path.join(sam2_path, checkpoint_file),
            os.path.join(current_dir, "checkpoints", checkpoint_file),
        ]
        for checkpoint_path in possible_paths:
            if os.path.exists(checkpoint_path):
                print(f"找到权重文件: {checkpoint_path}")
                return checkpoint_path
        print(f"未找到权重文件: {checkpoint_file}")
        return None

    # ---------- 模型加载 ----------

    def load_model(self, progress_callback: Optional[Callable[[float, str], None]] = None) -> bool:
        """加载 SAM2 模型 + 优先微调权重"""
        if not SAM2_AVAILABLE:
            print("SAM2 不可用")
            return False
        if self.is_loaded:
            print("模型已加载")
            return True

        try:
            if progress_callback:
                progress_callback(10, "正在初始化 SAM2 模型...")

            model_config = self.model_configs.get(self.model_type,
                                                  self.model_configs["large"])
            print(f"正在加载模型: {model_config['model_name']}")

            config_path = self.find_config_path(model_config["config_file"])
            checkpoint_path = self.find_checkpoint_path(model_config["checkpoint"])
            if not config_path or not checkpoint_path:
                return False

            if progress_callback:
                progress_callback(30, "正在加载基础权重...")

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            print(f"使用设备: {device}")

            self.model = build_sam2(config_path, checkpoint_path, device=str(device))

            if progress_callback:
                progress_callback(50, "正在初始化预测器...")

            self.predictor = SAM2ImagePredictor(self.model)

            # 尝试加载你训练得到的微调权重
            if self.finetuned_weights and os.path.exists(self.finetuned_weights):
                print(f"尝试加载微调权重: {self.finetuned_weights}")
                state = torch.load(self.finetuned_weights, map_location=device)
                # 直接覆盖 predictor.model 的权重
                self.predictor.model.load_state_dict(state, strict=False)
                print("✅ 已加载微调权重")
            else:
                print("⚠ 未找到微调权重，将使用原始 SAM2 权重")

            self.is_loaded = True

            if progress_callback:
                progress_callback(100, "模型加载完成!")

            print(f"✅ SAM2 模型加载成功: {model_config['model_name']}")
            return True

        except Exception as e:
            print(f"❌ 加载 SAM2 模型失败: {e}")
            import traceback
            traceback.print_exc()
            return False

    # ---------- 点提示分割----------

    def segment_with_points(self, image: np.ndarray,
                            points, labels,
                            progress_callback: Optional[Callable[[float, str], None]] = None):
        """
        使用正/负点提示分割（image 为原图 RGB HxWx3）。
        """
        orig_size = image.shape[:2]

        if not self.is_loaded or self.predictor is None:
            print("模型未加载")
            return None

        try:
            if progress_callback:
                progress_callback(10, "正在设置图像...")

            if image.dtype != np.uint8:
                image = image.astype(np.uint8)

            self.predictor.set_image(image)

            if progress_callback:
                progress_callback(40, "正在处理点提示...")

            input_points = np.array([[p[0], p[1]] for p in points])
            input_labels = np.array(labels)

            if progress_callback:
                progress_callback(70, "正在进行分割预测...")

            masks, scores, _ = self.predictor.predict(
                point_coords=input_points,
                point_labels=input_labels,
                multimask_output=False,
                mask_input=None
            )

            best_mask = masks[0]
            print(f"分割完成 - IoU 评分（模型内部估计）: {scores[0]:.4f}")

            best_mask = cv2.resize(
                best_mask.astype(np.uint8),
                (orig_size[1], orig_size[0]),
                interpolation=cv2.INTER_NEAREST
            )

            # 只保留最大连通区域
            try:
                kernel = np.ones((3, 3), np.uint8)
                best_mask = cv2.morphologyEx(best_mask.astype(np.uint8),
                                             cv2.MORPH_CLOSE, kernel)
                num_labels, labels_cc, stats, _ = cv2.connectedComponentsWithStats(
                    best_mask.astype(np.uint8)
                )
                if num_labels > 1:
                    max_area_index = np.argmax(stats[1:, cv2.CC_STAT_AREA]) + 1
                    best_mask = (labels_cc == max_area_index).astype(np.uint8)
                    print(f"选择最大连通区域，面积: {stats[max_area_index, cv2.CC_STAT_AREA]} 像素")
            except Exception as e:
                print(f"后处理失败: {e}")

            return best_mask.astype(bool)

        except Exception as e:
            print(f"SAM2 分割失败: {e}")
            import traceback
            traceback.print_exc()
            return None

    # ---------- 滑窗分割（全图自动扫描，适配训练预处理） ----------

    def _infer_tile_auto(self,
                         tile_rgb: np.ndarray,
                         device: torch.device,
                         point_grid: int = 2,
                         score_thresh: float = 0.5) -> np.ndarray:
        """
        对单个 tile 进行自动分割：
        - 使用与训练一致的 1024 预处理
        - 在 1024 空间上均匀采样 point_grid x point_grid 个正样本点
        - 对每个点跑一次 mask decoder，IoU 估计得分 < score_thresh 的丢弃
        - 将所有合格 mask 做 OR 合并
        返回：tile 尺度上的 bool 掩膜 (tile_h, tile_w)
        """
        if self.predictor is None:
            return np.zeros(tile_rgb.shape[:2], dtype=bool)

        h_t, w_t = tile_rgb.shape[:2]

        # 预处理到 1024x1024（与训练集保持一致）
        with torch.no_grad():
            img_tensor = preprocess_image_np_to_tensor(tile_rgb, device)
            img_1024 = (img_tensor.squeeze(0)
                        .permute(1, 2, 0)
                        .detach().cpu().numpy() * 255).astype(np.uint8)

        # SAM2 以 1024x1024 作为“原始分辨率”
        self.predictor.set_image(img_1024)
        mask_acc_1024 = np.zeros((1024, 1024), dtype=bool)

        with torch.no_grad():
            for gy in range(point_grid):
                for gx in range(point_grid):
                    # 在 1024 空间均匀取一点
                    y = (gy + 0.5) * 1024.0 / point_grid
                    x = (gx + 0.5) * 1024.0 / point_grid

                    input_points = np.array([[[x, y]]], dtype=np.float32)  # [1,1,2]
                    input_labels = np.array([[1]], dtype=np.int64)

                    mask_input, unnorm_coords, labels, _ = self.predictor._prep_prompts(
                        input_points, input_labels,
                        box=None, mask_logits=None,
                        normalize_coords=True
                    )

                    sparse_emb, dense_emb = self.predictor.model.sam_prompt_encoder(
                        points=(unnorm_coords, labels), boxes=None, masks=None
                    )

                    high_res_feats = [
                        f[-1].unsqueeze(0)
                        for f in self.predictor._features["high_res_feats"]
                    ]

                    low_res_masks, prd_scores, _, _ = \
                        self.predictor.model.sam_mask_decoder(
                            image_embeddings=self.predictor._features["image_embed"][-1].unsqueeze(0),
                            image_pe=self.predictor.model.sam_prompt_encoder.get_dense_pe(),
                            sparse_prompt_embeddings=sparse_emb,
                            dense_prompt_embeddings=dense_emb,
                            multimask_output=True,
                            repeat_image=False,
                            high_res_features=high_res_feats,
                        )

                    prd_masks = self.predictor._transforms.postprocess_masks(
                        low_res_masks, self.predictor._orig_hw[-1]
                    )  # [1,3,H,W]，H=W=1024

                    logits = prd_masks[:, 0]      # [1,1024,1024]
                    scores = prd_scores[:, 0]     # [1]
                    score = float(scores.mean().item())

                    if score < score_thresh:
                        continue

                    prob = torch.sigmoid(logits)
                    bin_mask = (prob > 0.5)[0].detach().cpu().numpy().astype(bool)
                    mask_acc_1024 |= bin_mask

        # 将 1024 掩膜缩放回 tile 原始大小
        if h_t == 1024 and w_t == 1024:
            mask_tile = mask_acc_1024
        else:
            mask_tile = cv2.resize(
                mask_acc_1024.astype(np.uint8),
                (w_t, h_t),
                interpolation=cv2.INTER_NEAREST
            ).astype(bool)

        return mask_tile

    def sliding_window_inference(self,
                                 image: np.ndarray,
                                 window_size: int = 1024,
                                 stride: int = 512,
                                 point_grid: int = 2,
                                 score_thresh: float = 0.5,
                                 progress_callback: Optional[Callable[[float, str], None]] = None,
                                 tile_callback: Optional[Callable[[np.ndarray], None]] = None
                                 ) -> np.ndarray:
        """
        对整幅大图进行自动滑窗分割（不依赖人工点击）
        - image: 原图 RGB HxWx3
        - 返回 full_mask: bool [H,W]
        - progress_callback(p, msg): 用于 GUI 进度条
        - tile_callback(mask_so_far): 用于 GUI 热更新 overlay（mask_so_far 是当前累积的整幅图掩膜）
        """
        if not self.is_loaded or self.predictor is None:
            raise RuntimeError("SAM2 模型尚未加载")

        H, W = image.shape[:2]
        device = next(self.predictor.model.parameters()).device
        full_mask = np.zeros((H, W), dtype=bool)

        # 所有 tile 坐标
        tiles = []
        for y0 in range(0, H, stride):
            for x0 in range(0, W, stride):
                y1 = min(y0 + window_size, H)
                x1 = min(x0 + window_size, W)
                tiles.append((y0, y1, x0, x1))

        total_tiles = len(tiles)
        if total_tiles == 0:
            return full_mask

        for idx, (y0, y1, x0, x1) in enumerate(tiles):
            tile_rgb = image[y0:y1, x0:x1, :]

            tile_mask = self._infer_tile_auto(
                tile_rgb, device,
                point_grid=point_grid,
                score_thresh=score_thresh
            )

            # 累积到 full_mask
            h_sub = y1 - y0
            w_sub = x1 - x0
            full_mask[y0:y1, x0:x1] |= tile_mask[:h_sub, :w_sub]

            # 进度更新
            if progress_callback is not None:
                p = 100.0 * (idx + 1) / total_tiles
                msg = f"滑窗分割 {idx + 1}/{total_tiles}"
                progress_callback(p, msg)

            # 热更新 GUI overlay
            if tile_callback is not None:
                tile_callback(full_mask.copy())

        return full_mask
