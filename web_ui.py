import io
from contextlib import redirect_stdout
import base64

from flask import Flask, render_template, jsonify
from flask import Response
from flask import request

import csv, io

import cv2

import microscan_densitometer as md

def dummy_calibrate_function():
    print("fake calibrate function called")
    # create a dummy image for demonstration purposes
    sample_image = cv2.imread("static/sample_image.png")

    return sample_image

def dummy_sample_function():
    print("fakes sample function called")
    # create a dummy image for demonstration purposes
    sample_image = cv2.imread("static/sample_image.png")
    sample_image = sample_image * 0.5  # Darken the image for demonstration purposes

    sample_graph = cv2.imread("static/sample_graph.png")

    well_names = ["Well A", "Well B", "Well C"]
    densities = [1.0, 0.8, 1.2]

    return well_names, densities, sample_image, sample_graph

def write_measurement_csv(file, well_names, densities):
    writer = csv.writer(file)
    writer.writerow(["Well Name", "Density"])
    for well_name, density in zip(well_names, densities):
        writer.writerow([well_name, density])

app = Flask(__name__)

latest_csv = None

log_lines = []

def log(msg):
    log_lines.append(msg + "\n")

@app.route("/log")
def get_log():
    since = int(request.args.get("since", 0))
    return jsonify(lines=log_lines[since:], next=len(log_lines))

@app.route("/download/measurement.csv")
def download_csv():
    if latest_csv is None:
        return Response("No measurement yet", 404)
    return Response(
        latest_csv,
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=measurement.csv"},
    )

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/run-calibrate", methods=["POST"])
def run_calibrate():
    log_lines.clear()

    buffer = io.StringIO()
    with redirect_stdout(buffer):
        image = md.calibrate_densitometer(log_lines)

    image_b64 = None
    if image is not None:
        ok, png = cv2.imencode(".png", image)
        if ok:
            image_b64 = base64.b64encode(png.tobytes()).decode("ascii")

    return jsonify(status="ok", output=buffer.getvalue(), image=image_b64)

@app.route("/run-sample", methods=["POST"])
def run_sample():

    global latest_csv
    log_lines.clear()

    buffer = io.StringIO()
    with redirect_stdout(buffer):
        well_names, densities, image, graph = md.sample_densities(log_lines)

    image_b64 = None
    if image is not None:
        ok, png = cv2.imencode(".png", image)
        if ok:
            image_b64 = base64.b64encode(png.tobytes()).decode("ascii")

    graph_b64 = None
    if graph is not None:
        ok, png = cv2.imencode(".png", graph)
        if ok:
            graph_b64 = base64.b64encode(png.tobytes()).decode("ascii")

    csv_buf = io.StringIO()
    write_measurement_csv(csv_buf, well_names, densities)
    latest_csv = csv_buf.getvalue()

    return jsonify(status="ok", output=buffer.getvalue(), image=image_b64, graph=graph_b64)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)