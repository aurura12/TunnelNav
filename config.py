"""Configuration parameters for IMU dead reckoning prototype."""

DATA_PATH = "dataset/260316_Data/260316_Data.csv"
PROCESSED_DIR = "data"

# Data preprocessing
WINDOW_SIZE = 20        # past frames for CNN input (~2 seconds at 10Hz)
PREDICT_HORIZON = 10    # future frames for prediction target (~1 second)
STRIDE = 5              # sliding window stride

# IMU features (column indices in CSV)
IMU_COLS = [18, 19, 20, 21, 22, 23]            # AccX,Y,Z, GyroX,Y,Z
AUX_COLS = [4, 26]                              # HeadingRaw, VehSpdRaw
TARGET_COLS_IMU = [18, 19, 20, 21, 22, 23]    # same IMU cols for prediction
TARGET_COLS_AUX = [4, 26]                       # HeadingRaw, VehSpdRaw
SV_COL = 7                                      # UsedSVRaw
TIME_COL = 0                                    # Time
LAT_COL = 1                                     # LatitudeRaw
LON_COL = 2                                     # LongitudeRaw
ALT_COL = 3                                     # AltitudeRaw
YAW_COL = 47                                    # CMCCYaw (rad)
PITCH_COL = 46                                  # CMCCPitch (rad)
STATE_COL = 30                                  # INSNTripState

# Model
CNN_CHANNELS = [32, 32]     # Conv1d channel dimensions
CNN_KERNEL = 5              # Conv1d kernel size
DROPOUT = 0.1               # dropout rate
OUTPUT_DIM = 6              # predict IMU correction (6-channel)

# Training
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
EPOCHS = 50
EARLY_STOP_PATIENCE = 10
TRAIN_SPLIT = 0.7           # first 70% of GNSS+ data for training

# EKF noise (initial guesses, CNN will adapt these)
GYRO_NOISE_STD = 0.01       # rad/s/sqrt(Hz)
ACCEL_NOISE_STD = 0.001     # g/sqrt(Hz)
GPS_POS_NOISE_STD = 5.0     # meters

# Coordinate conversion (reference point ~Chongqing)
REF_LAT = 29.9894
REF_LON = 107.9008
