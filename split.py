import os
import random
import shutil

# --- Configuration using your exact paths ---
SOURCE_DIR = r"D:\Python Projects\Chest Disease Analyser\Dataset\COVID19_Pneumonia_Normal_Chest_Xray_PA_Dataset"
OUTPUT_DIR = r"D:\Python Projects\Chest Disease Analyser\Model\dataset"

# Split ratios (must sum to 1.0)
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Set a random seed for reproducible splits
RANDOM_SEED = 42
random.seed(RANDOM_SEED)


def split_dataset():
  if not os.path.exists(SOURCE_DIR):
    print(f"Error: Source directory '{SOURCE_DIR}' does not exist.")
    return

  # Create output directories if they don't exist
  for split in ["atrain", "bvalidate", "test"]:
    os.makedirs(os.path.join(OUTPUT_DIR, split), exist_ok=True)

  # Get all class names (covid, normal, pneumonia)
  classes = [
      d
      for d in os.listdir(SOURCE_DIR)
      if os.path.isdir(os.path.join(SOURCE_DIR, d))
  ]

  print(f"Found classes: {classes}\n")

  for class_name in classes:
    class_path = os.path.join(SOURCE_DIR, class_name)
    images = [
        f
        for f in os.listdir(class_path)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ]

    # Shuffle images randomly
    random.shuffle(images)

    total_images = len(images)
    train_end = int(total_images * TRAIN_RATIO)
    val_end = train_end + int(total_images * VAL_RATIO)

    # Split the file lists
    train_images = images[:train_end]
    val_images = images[train_end:val_end]
    test_images = images[val_end:]

    # Helper function to copy files
    def copy_files(image_list, split_name):
      target_dir = os.path.join(OUTPUT_DIR, split_name, class_name)
      os.makedirs(target_dir, exist_ok=True)
      for img in image_list:
        src_path = os.path.join(class_path, img)
        dst_path = os.path.join(target_dir, img)
        shutil.copy(src_path, dst_path)

    # Copy files to their respective split directories
    copy_files(train_images, "atrain")
    copy_files(val_images, "bvalidate")
    copy_files(test_images, "test")

    print(
        f"Class [{class_name}] -> Train: {len(train_images)}, Val:"
        f" {len(val_images)}, Test: {len(test_images)}"
    )

  print("\nDataset split completed successfully!")


if __name__ == "__main__":
  split_dataset()