import os
import glob
import shutil
import trackeval
from trackeval.datasets import MotChallenge2DBox
from trackeval.metrics import HOTA, CLEAR, Identity


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    pred_dir = os.path.join(base_dir, "outputs", "pred", "train")
    gt_dir = os.path.join(base_dir, "data", "MOT20", "train")
    output_dir = os.path.join(base_dir, "outputs", "eval_results")

    # 1. Tự động quét các sequence đã có kết quả trong outputs/pred/train/
    pred_files = sorted(glob.glob(os.path.join(pred_dir, "*.txt")))
    if not pred_files:
        print("❌ Không tìm thấy file kết quả nào trong thư mục outputs/pred/train/!")
        print("💡 Hãy chạy 'python src/main.py' trước để sinh file dự đoán.")
        return

    # Lấy danh sách tên sequence (VD: ['MOT20-01'])
    seq_names = [os.path.splitext(os.path.basename(f))[0] for f in pred_files]
    seq_info = {seq: None for seq in seq_names}

    print("=" * 60)
    print(f"🚀 BẮT ĐẦU ĐÁNH GIÁ ĐỘ CHÍNH XÁC VỚI TRACKEVAL")
    print(f"   Các sequence tìm thấy: {seq_names}")
    print(f"   Thư mục Ground Truth : {gt_dir}")
    print(f"   Thư mục Predictions  : {pred_dir}")
    print("=" * 60)

    # 2. Cấu hình Evaluator
    eval_config = {
        'USE_PARALLEL': False,
        'NUM_PARALLEL_CORES': 1,
        'BREAK_ON_ERROR': True,
        'RETURN_ON_ERROR': False,
        'LOG_ON_ERROR': 'error.log',
        'PRINT_RESULTS': True,
        'PRINT_ONLY_COMBINED': False,
        'PRINT_CONFIG': False,
        'TIME_PROGRESS': False,
        'DISPLAY_LESS_PROGRESS': False,
        'OUTPUT_SUB_FOLDER': '',
        'OUTPUT_EMPTY_CLASSES': False,
    }

    # 3. Cấu hình Dataset MOT20
    dataset_config = {
        'GT_FOLDER': gt_dir,
        'TRACKERS_FOLDER': os.path.join(base_dir, "outputs"),
        'TRACKERS_TO_EVAL': ['pred'],
        'BENCHMARK': 'MOT20',
        'SPLIT_TO_EVAL': 'train',
        'SKIP_SPLIT_FOL': True,
        'TRACKER_SUB_FOLDER': 'train',
        'CLASSES_TO_EVAL': ['pedestrian'],
        'SEQ_INFO': seq_info,
        'OUTPUT_FOLDER': output_dir,
        'PRINT_CONFIG': False,
    }

    evaluator = trackeval.Evaluator(eval_config)
    dataset_list = [MotChallenge2DBox(dataset_config)]
    metrics_list = [HOTA(), CLEAR(), Identity()]

    # 4. Thực thi đánh giá
    output_res, output_msg = evaluator.evaluate(dataset_list, metrics_list)

    # Đưa file kết quả từ outputs/eval_results/pred/ ra thẳng outputs/eval_results/ và xoá folder pred/
    pred_out_dir = os.path.join(output_dir, "pred")
    if os.path.isdir(pred_out_dir):
        for fname in os.listdir(pred_out_dir):
            shutil.move(os.path.join(pred_out_dir, fname), os.path.join(output_dir, fname))
        os.rmdir(pred_out_dir)

    print("\n" + "=" * 60)
    print("✅ ĐÁNH GIÁ HOÀN TẤT THÀNH CÔNG!")
    print(f"   {output_dir}/")
    print("=" * 60)


if __name__ == "__main__":
    main()
