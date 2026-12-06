import matplotlib
import numpy as np
import math
import csv
import time
import sys

import cv2

from picamera2 import Picamera2

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

    
SENSOR_WIDTH = int(2592 / 2)
SENSOR_HEIGHT = int(1944 / 2)

WELL_DETECTION_EXPOSURE = -4
WELL_SAMPLE_EXPOSURE = -3

def initialize_camera(exposure_duration):
    camera = Picamera2()

    config = camera.create_still_configuration(
        main={"size": (640, 480)},  # keep this small to save RAM/CPU
        raw={"size": (2592, 1944), "format": "SGBRG10"},
        buffer_count=1,
    )

    camera.configure(config)
    apply_camera_settings(camera, exposure_duration)
    camera.start()

    return camera
    
def apply_camera_settings(camera, exposure_duration):
    # convert seconds to microseconds for the camera control
    exposure_duration_us = int(exposure_duration * 1e6)
    
    if exposure_duration <= (1 /30):
        frame_duration = int((1 / 30) * 1e6)
    else:
        frame_duration = int(exposure_duration * 1.1 * 1e6)

    camera.set_controls(
        {
            "AeEnable": False,
            "ExposureTime": exposure_duration_us,
            "AwbEnable": False,
            "ColourGains": (1.0, 1.0),
            "AnalogueGain": 1.0,
            "NoiseReductionMode": 0,
            "FrameDurationLimits": (
                frame_duration,
                frame_duration,
            ),
            }
        )


def capture_image(camera, samples=1):

    denoised_image = np.zeros((SENSOR_HEIGHT, SENSOR_WIDTH), np.float32)

    for sample in range(samples):
        image = np.zeros((SENSOR_HEIGHT, SENSOR_WIDTH), np.float32)

        print(f"Capturing sample {sample + 1}/{samples}...")
        request = camera.capture_request()

        try:
            raw = request.make_array("raw")
            main = request.make_array("main")
            frame = raw.view(np.uint16).reshape(1944, 2592).copy()
            frame = frame[1::2, 0::2]

            print("frame max", np.max(frame))
            print("frame min", np.min(frame))
        
        finally:
            request.release()

        image = frame.astype(np.float32) / 1023.0  # Normalize to [0, 1] range

        weight = 1 / (sample + 1)
        denoised_image = cv2.addWeighted(image, weight, denoised_image, (1 - weight), 0)

    cv2.imwrite("image.png", (main).astype(np.uint8))
    cv2.imwrite("image_raw.png", (image * 255).astype(np.uint8))

    return denoised_image

def visualize_sample(image, centers):
    image_8bit = (np.clip(image, 0, 1) * 255).astype(np.uint8)
    color_image = cv2.cvtColor(image_8bit, cv2.COLOR_GRAY2BGR)
    
    for center in centers:
        cv2.circle(color_image, (center), 7, (0, 0, 255), thickness=5)

    visualization = cv2.resize(color_image, (1296,972))

    return visualization


def find_well_centers(image):

    image_8bit = (np.clip(image, 0, 1) * 255).astype(np.uint8)
    image_8bit = cv2.blur(image_8bit, (5, 5))
    cv2.imwrite("image_blurred.png", image_8bit)

    params = cv2.SimpleBlobDetector_Params()
    
    # Look for bright blobs
    params.filterByColor = True
    params.blobColor = 255

    # Threshold range
    params.minThreshold = 12
    params.maxThreshold = 256
    params.thresholdStep = 5

    # Blob size
    params.filterByArea = False
    #params.minArea = 300
    #params.maxArea = 2000

    # Shape filtering
    params.filterByCircularity = True
    params.minCircularity = 0.5

    params.filterByConvexity = False
    params.filterByInertia = False

    detector = cv2.SimpleBlobDetector_create(params)
    
    ret, centers = cv2.findCirclesGrid(
        image_8bit,
        (12, 8),
        flags=cv2.CALIB_CB_SYMMETRIC_GRID,
        blobDetector=detector
    )
    if centers is None or len(centers) == 0:
        raise ValueError(f"No Well centers found.")
        sys.exit(1)

    if len(centers) != 96:
        raise ValueError(f"Expected 96 well centers, but found {len(centers)}.")
        sys.exit(1)

    centers_list = []

    for center in centers:
        x, y = map(int, center[0])
        centers_list.append((x,y))

    return centers_list

def sample_wells(image, well_centers):

    values = []

    for center in well_centers:
        mask = np.zeros(image.shape, dtype=np.uint8)

        cv2.circle(
            mask,
            center,
            7,
            255,
            thickness=-1
        )

        mean_value = cv2.mean(image, mask=mask)[0]

        values.append(mean_value)

    return values

def calculate_densities(samples, calibration_values):

    densities = []

    for sample, calibration in zip(samples, calibration_values):
        density = math.log10(calibration / sample)
        density = round(density, 2)
        density = max(0, min(density, 3))  # Clamp density to [0, 3]

        densities.append(density)

    return densities

def read_well_names():
    with open("resources/well_names.csv", "r", newline="") as file:
        reader = csv.reader(file)
        names = [row[0] for row in reader]

    return names

def write_calibration_csv(well_names, well_centers, well_values):
    with open("calibration.csv", "w", newline="") as file:
        writer = csv.writer(file)

        writer.writerow(["Well", "X", "Y", "Value"])

        for well_name, well_center, well_value in zip(well_names, well_centers, well_values):

            x_value = well_center[0]
            y_value = well_center[1]

            writer.writerow([well_name, x_value, y_value, well_value])

def read_calibration_csv():

    well_names = []
    well_centers = []
    well_values = []

    with open("calibration.csv", "r", newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            well_names.append(row["Well"])
            well_centers.append((int(row["X"]), int(row["Y"])))
            well_values.append(float(row["Value"]))

    return well_names, well_centers, well_values

def plot_densities(well_names, densities):

    fig, ax = plt.subplots(figsize=(14, 6))

    x = np.arange(len(well_names))

    ax.scatter(x, densities, color='blue', marker='o')

    ax.set_xticks(x)
    ax.set_xticklabels(well_names, rotation=90)

    ax.set_xlabel('Well Names')
    ax.set_ylabel('Densities')
    ax.set_title('Well Densities')

    ax.set_ylim(0, 1)
    ax.set_xlim(-0.5, len(well_names) - 0.5)

    fig.tight_layout()

    fig.canvas.draw()
    plt_img = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()

    plt.close(fig)

    return plt_img

def log(msg, log_lines):
    log_lines.append(msg + "\n")

def calibrate_densitometer(log_lines):
    log("Beginning densitometer calibration...", log_lines)
    log("locating well centers...", log_lines)

    well_names = read_well_names() #read well names

    log("Starting Camera", log_lines)
    camera = initialize_camera(5) #initialize camera with detection exposure
    log("Capturing well image", log_lines)
    locate_image = capture_image(camera, samples=1) # capture calibration image
    log("closing camera", log_lines)
    camera.stop()
    camera.close()

    log("Finding well centers", log_lines)
    well_centers = find_well_centers(locate_image) #locate well centers
    log("well centers found:", log_lines)

    log("restarting camera for sampling", log_lines)
    camera =initialize_camera(1) #initialize camera with detection exposure
    log("Capturing calibration image", log_lines)
    image = capture_image(camera, samples=5) # capture calibration image
    log("closing camera", log_lines)
    camera.stop()
    camera.close()

    log("Sampling well values", log_lines)
    well_values = sample_wells(image, well_centers) #Sample values from each center

    log("Saving Calibration CSV", log_lines)
    write_calibration_csv(well_names, well_centers, well_values) # export calibration file

    wells_visualization = visualize_sample(locate_image, well_centers)
    log("Calibration complete", log_lines)

    return wells_visualization


def sample_densities(log_lines):
    log("Beginning densitometer sampling...", log_lines)
    well_names, well_centers, calibration_values = read_calibration_csv()

    log("Starting Camera", log_lines)
    camera = initialize_camera(1) #initialize camera with detection exposure

    log("Capturing sample image", log_lines)
    image = capture_image(camera, samples=5) # capture calibration image

    log("closing camera", log_lines)
    camera.stop()
    camera.close()

    log("Sampling well values", log_lines)
    well_values = sample_wells(image, well_centers) #Sample values from each center
    log("Calculating densities", log_lines)
    well_densities = calculate_densities(well_values, calibration_values)

    visualization = visualize_sample(image, well_centers)

    graph = plot_densities(well_names, well_densities)

    log("Sampling complete", log_lines)

    return well_names, well_densities, visualization, graph