import os

# ── Local Dataset Paths ──
BASE_PATH = os.path.join(os.getcwd(), "dataset")
IMAGE_DIR = os.path.join(BASE_PATH, "images")
CSV_PATH = os.path.join(BASE_PATH, "styles.csv")

# If styles.csv is inside myntradataset, uncomment the following:
# CSV_PATH = os.path.join(BASE_PATH, "myntradataset", "styles.csv")

# ── Feature Columns ──
TABULAR_COLS = ["gender", "subCategory", "articleType",
				"baseColour", "season", "usage"]
TARGET_COL = "masterCategory"

# ── All 7 Class Names ──
MASTER_CATEGORIES = [
	"Apparel", "Accessories", "Footwear",
	"Personal Care", "Free Items", "Sporting Goods", "Home"
]
NUM_CLASSES = 7

# ── Image Settings ──
IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# ── Model Architecture ──
FEATURE_DIM = 128

# ── Training Hyperparameters ──
BATCH_SIZE = 32
EPOCHS = 10
LR = 0.001
WEIGHT_DECAY = 1e-4

# ── Split Settings ──
TEST_SIZE = 0.2
RANDOM_STATE = 42

# ── Save Paths ──
ENCODER_PATH = "encoders.pkl"
MODEL_PATH = "best_model.pth"
CONFUSION_IMG_PATH = "confusion_matrix.png"
CURVES_IMG_PATH = "training_curves.png"

# ── Useful runtime defaults ──
NUM_WORKERS = 2

# ── Verify paths on import ──
if __name__ == "__main__":
	print("BASE_PATH exists:", os.path.exists(BASE_PATH))
	print("IMAGE_DIR exists:", os.path.exists(IMAGE_DIR))
	print("CSV_PATH  exists:", os.path.exists(CSV_PATH))
