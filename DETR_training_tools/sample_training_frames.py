#!/usr/bin/env python3
"""
从40个数据集路径中各随机抽取1个视频的5帧，共200张图片用于DETR训练。
覆盖4种夹爪类型：旧夹爪、旧夹爪UDAS、新夹爪、新夹爪UDAS
"""
import cv2
import random
from pathlib import Path
import json

# 40个数据集路径
DATASET_PATHS = [
    # 旧夹爪 (10)
    "/mnt/vepfs01/output/multi_task/datasets/lerobot/202510_all_WB/20250918_Snacks_PlaceOnSnackTable_V1_Moz1WB/videos/chunk-000/cam_high",
    "/mnt/vepfs01/output/multi_task/datasets/lerobot/202510_all_base/20251103_VLN_PushChair_office_V4_Moz1Base_1103/videos/chunk-000/cam_high",
    "/mnt/vepfs01/output/multi_task/datasets/lerobot/202510_all_base/20251104_VLN_LightUp_Moz1Base_1103/videos/chunk-000/cam_high",
    "/mnt/vepfs01/output/multi_task/datasets/lerobot/insert/20251217_insert_series_836_840_864_886_893/videos/chunk-000/cam_high",
    "/mnt/vepfs01/output/multi_task/datasets/lerobot/InsertStrawIntoBottle/20250728_moz1_Y_multi_task_insert_straw_into_bottle_p2/videos/chunk-000/cam_high",
    "/mnt/vepfs01/output/multi_task/datasets/lerobot/InsertStrawIntoBottle/20250728_moz1_Y_multi_task_insert_straw_into_bottle_p4/videos/chunk-000/cam_high",
    "/mnt/vepfs01/output/multi_task/datasets/lerobot/Microwave/20251013_Microwave_artificial_dagger_Moz1WB/videos/chunk-000/cam_high",
    "/mnt/vepfs01/output/multi_task/datasets/lerobot/Microwave/20251027_Microwave_putandtake_v2_Moz1WB_repull/videos/chunk-000/cam_high",
    "/mnt/vepfs01/output/multi_task/datasets/lerobot/OpenUmbrella/20250827_OpenUmbrella_moz1/videos/chunk-000/cam_high",
    "/mnt/vepfs01/output/multi_task/datasets/lerobot/OrganizePencilCase/20250902_OrganizePencilCase_PutItemsInCase_Moz1/videos/chunk-000/cam_high",

    # 旧夹爪UDAS (10)
    "/mnt/vepfs01/output/multi_task/datasets/lerobot/OpenPen/20250827_OpenPen_HRPI2/videos/chunk-000/cam_high",
    "/mnt/vepfs01/output/multi_task/datasets/lerobot/oldscene/20251212_oldscene_test_exploratory_HRPI/videos/chunk-000/cam_high",
    "/mnt/vepfs01/output/multi_task/datasets/lerobot/newscene/20251209_newscene_exploratory_HRPI_6k_annotated/videos/chunk-000/cam_high",
    "/mnt/vepfs01/output/multi_task/datasets/lerobot/InsertFlower/20250826_InsertFlower_HRPI2/videos/chunk-000/cam_high",
    "/mnt/vepfs01/output/multi_task/datasets/lerobot/insert/20251013to17_insert_HRPI/videos/chunk-000/cam_high",
    "/mnt/vepfs01/output/multi_task/datasets/lerobot/HeightGenralization/20250901_HeightGenralization_PickPlace hrpi-dc04_hrpi2/videos/chunk-000/cam_high",
    "/mnt/vepfs01/output/multi_task/datasets/lerobot/HeightGenralization/20250901_HeightGenralization_PickPlace hrpi-dc16_hrpi2/videos/chunk-000/cam_high",
    "/mnt/vepfs01/output/multi_task/datasets/lerobot/exploratory/20251128_exploratory_HRPI_480p_raw_v1/videos/chunk-000/cam_high",
    "/mnt/vepfs01/output/multi_task/datasets/lerobot/FoldClothes/20250813_FoldClothes_Adjust_HRPI",
    "/mnt/vepfs01/output/multi_task/datasets/lerobot/202510_finetune/20251021to27_insert_HRPI/videos/chunk-000/cam_high",

    # 新夹爪 (10)
    "/mnt/vepfs01/output/klayzhou/datasets/20260330_basketball_NewGripper_Moz1WB/videos/chunk-000/cam_high",
    "/mnt/vepfs01/output/klayzhou/datasets/DrawerPNP/20260316_DrawerPNP_NewGripper_Moz1WB/videos/chunk-000/cam_high",
    "/mnt/vepfs01/output/klayzhou/datasets/PickPlaceEverything_Moz1/videos/chunk-000/cam_high",
    "/mnt/vepfs01/output/klayzhou/datasets/PickPlaceEverything_Moz1/videos/chunk-001/cam_high",
    "/mnt/vepfs01/output/klayzhou/datasets/PickPlaceEverything_Moz1/videos/chunk-002/cam_high",
    "/mnt/vepfs01/output/klayzhou/datasets/PickPlaceONLY_Moz1/videos/chunk-000/cam_high",
    "/mnt/vepfs01/output/klayzhou/datasets/splitplate4/20260312_splitplate_UDAS/videos/chunk-000/cam_high",
    "/mnt/vepfs01/output/klayzhou/datasets/PickPlaceONLY_Moz1_cjb/videos/chunk-000/cam_high",
    "/mnt/vepfs01/output/multi_task/datasets/lerobot/TossToyIntoBox/20251204_TossToyIntoBox_Toss_Moz1WB/videos/chunk-000/cam_high",
    "/mnt/vepfs01/output/multi_task/datasets/lerobot/ToggleZipLamp/20250807_ToggleZipLamp_moz1_p1/videos/chunk-000/cam_high",

    # 新夹爪UDAS (10)
    "/mnt/vepfs01/output/klayzhou/datasets/20260330_BlockSorting_UDAS/videos/chunk-000/cam_high",
    "/mnt/vepfs01/output/klayzhou/datasets/PickPlaceEverything_UDAS/videos/chunk-000/cam_high",
    "/mnt/vepfs01/output/klayzhou/datasets/PickPlaceEverything_UDAS/videos/chunk-001/cam_high",
    "/mnt/vepfs01/output/klayzhou/datasets/SkewerFruit_UDAS/videos/chunk-000/cam_high",
    "/mnt/vepfs01/output/klayzhou/datasets/Sort_out_toy_UDAS/videos/chunk-000/cam_high",
    "/mnt/vepfs01/output/klayzhou/datasets/Splitplate_all_UDAS/videos/chunk-000/cam_high",
    "/mnt/vepfs01/output/multi_task/datasets/lerobot/UDAS_raw/3588_MovePickPlace_filtered/videos/chunk-000/cam_high",
    "/mnt/vepfs01/output/multi_task/datasets/lerobot/UDAS_raw/Peninpenhold/videos/chunk-000/cam_high",
    "/mnt/vepfs01/output/multi_task/datasets/lerobot/UDAS_raw/VLNSandbag_world/videos/chunk-000/cam_high",
    "/mnt/vepfs01/output/multi_task/datasets/lerobot/UDAS_raw/WipeTable_give_z/videos/chunk-000/cam_high",
]

OUTPUT_DIR = Path("/mnt/vepfs01/output/klayzhou/data_preparation/training_frames")
FRAMES_PER_VIDEO = 5

def sample_frames_from_video(video_path: Path, n_frames: int = 5) -> list:
    """从视频中随机采样n帧"""
    cap = cv2.VideoCapture(str(video_path))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames < n_frames:
        # 如果视频帧数不足，均匀采样
        frame_indices = list(range(0, total_frames, max(1, total_frames // n_frames)))[:n_frames]
    else:
        # 随机采样，确保不重复
        frame_indices = sorted(random.sample(range(total_frames), n_frames))

    frames = []
    for idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frames.append((idx, frame))

    cap.release()
    return frames


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    metadata = []
    total_extracted = 0

    print(f"开始从 {len(DATASET_PATHS)} 个数据集中采样...")
    print(f"输出目录: {OUTPUT_DIR}")
    print("=" * 70)

    for dataset_idx, dataset_path in enumerate(DATASET_PATHS, 1):
        path = Path(dataset_path)

        # 检查路径是否存在
        if not path.exists():
            print(f"[{dataset_idx:2d}/40] ❌ 路径不存在: {dataset_path}")
            continue

        # 获取所有视频文件
        if path.is_file() and path.suffix == '.mp4':
            # 特殊情况：路径直接指向单个视频文件
            video_files = [path]
        else:
            video_files = sorted(path.glob("episode_*.mp4"))

        if not video_files:
            print(f"[{dataset_idx:2d}/40] ⚠️  无视频文件: {dataset_path}")
            continue

        # 随机选择1个视频
        selected_video = random.choice(video_files)

        # 采样5帧
        try:
            frames = sample_frames_from_video(selected_video, FRAMES_PER_VIDEO)

            if not frames:
                print(f"[{dataset_idx:2d}/40] ⚠️  无法读取帧: {selected_video.name}")
                continue

            # 保存帧
            for frame_idx, (original_idx, frame) in enumerate(frames):
                output_name = f"dataset{dataset_idx:02d}_ep{selected_video.stem.split('_')[-1]}_frame{frame_idx:02d}.png"
                output_path = OUTPUT_DIR / output_name
                cv2.imwrite(str(output_path), frame)

                metadata.append({
                    "filename": output_name,
                    "dataset_index": dataset_idx,
                    "dataset_path": str(dataset_path),
                    "video_file": selected_video.name,
                    "original_frame_index": original_idx,
                    "sample_index": frame_idx,
                })
                total_extracted += 1

            print(f"[{dataset_idx:2d}/40] ✓ {selected_video.name} → {len(frames)} 帧")

        except Exception as e:
            print(f"[{dataset_idx:2d}/40] ❌ 错误: {e}")
            continue

    # 保存元数据
    metadata_path = OUTPUT_DIR / "sampling_metadata.json"
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)

    print("=" * 70)
    print(f"✓ 完成！共提取 {total_extracted} 张图片")
    print(f"  图片目录: {OUTPUT_DIR}")
    print(f"  元数据: {metadata_path}")
    print(f"\n下一步：运行 python3 web_annotate.py 开始标注")


if __name__ == "__main__":
    random.seed(42)  # 固定随机种子，保证可复现
    main()
