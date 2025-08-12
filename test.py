import os
import requests
from dotenv import load_dotenv
load_dotenv()
API_KEY = os.getenv("GOOGLE_API_KEY")
url = "https://generativelanguage.googleapis.com/v1/models"
headers = {
    "x-goog-api-key": API_KEY
}
response = requests.get(url, headers=headers)
print("Status code:", response.status_code)
print("Response body:", response.text)
