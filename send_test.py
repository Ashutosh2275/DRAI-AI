import os

import requests


UPLOAD_URL = os.environ.get("DRAI_UPLOAD_URL", "http://192.168.29.128:5001/upload")


def main():
    data = {
        "label": "person12",
        "lat": "20.7568",
        "lon": "85.8245"
    }

    with open("sample.jpg", "rb") as image_file:
        files = {"file": image_file}
        response = requests.post(UPLOAD_URL, files=files, data=data, timeout=30)

    print("Status:", response.status_code)
    print("Response:", response.text)


if __name__ == "__main__":
    main()

