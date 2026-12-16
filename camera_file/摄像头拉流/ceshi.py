import cv2

url = "rtsp://admin:APQUKP@192.168.2.68:554/h264/ch1/main/av_stream"
cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
print("打开:", cap.isOpened())

ok, frame = cap.read()
print("读帧:", ok, None if frame is None else frame.shape)

if ok:
    cv2.imwrite(r"D:\CV_FILE\camma_file\test.jpg", frame)
cap.release()