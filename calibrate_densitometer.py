import microscan_densitometer as md

def main():
    camera = md.initialize_camera()
    
    md.calibrate_densitometer(camera)

if __name__ == "__main__":
    main()
