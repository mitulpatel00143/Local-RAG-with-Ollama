#################################################################################################################################################################
###############################   1.  IMPORTING MODULES AND INITIALIZING VARIABLES   ############################################################################
#################################################################################################################################################################
 
from dotenv import load_dotenv
import os
import requests
import sys
 
# Disable chained assignment warning (not used, but safe)
import pandas as pd
pd.options.mode.chained_assignment = None
 
# Load environment variables
load_dotenv()
 
# --- Validate required environment variables ---
required_env_vars = ["BRIGHTDATA_API_KEY", "DATASET_STORAGE_FOLDER"]
missing_vars = [var for var in required_env_vars if not os.getenv(var)]
 
if missing_vars:
    print(f"❌ Missing required environment variables: {', '.join(missing_vars)}")
    print("➡️  Please check your .env file and ensure all these variables are set.")
    sys.exit(1)
 
# --- Initialize ---
API_KEY = os.getenv("BRIGHTDATA_API_KEY")
DATASET_FOLDER = os.getenv("DATASET_STORAGE_FOLDER")
 
# Ensure dataset folder exists
os.makedirs(DATASET_FOLDER, exist_ok=True)
 
###############################   2.  DEFINE URLS TO SCRAPE   #############################################################
 
# 👉 Add your URLs here
urls = [
    "https://www.example.com",
    "https://en.wikipedia.org/wiki/Web_scraping",
    "https://www.bbc.com/news/technology"
]
 
if not urls:
    print("⚠️ No URLs provided. Please add at least one URL to scrape.")
    sys.exit(0)
 
###############################   3.  SCRAPE EACH URL USING JINA API   #####################################################
 
headers = {
    "Authorization": f"Bearer {API_KEY}"
}
 
print(f"🚀 Starting to scrape {len(urls)} URLs using Jina API...")
 
for i, url in enumerate(urls, start=1):
    target_url = url.strip()
    jina_url = f"https://r.jina.ai/{target_url}"
 
    print(f"\n🌐 [{i}/{len(urls)}] Fetching: {target_url}")
 
    try:
        response = requests.get(jina_url, headers=headers, timeout=60)
    except requests.RequestException as e:
        print(f"❌ Request failed for {target_url}: {e}")
        continue
 
    if response.status_code == 200:
        content = response.text
        file_name = os.path.join(DATASET_FOLDER, f"scraped_{i}.txt")
 
        with open(file_name, "w", encoding="utf-8") as f:
            f.write(content)
 
        print(f"✅ Saved content to {file_name}")
    else:
        print(f"⚠️ Failed to scrape {target_url}. Status: {response.status_code}")
        print(f"Response: {response.text[:200]}...")
 
print("\n🎉 Scraping completed successfully!")