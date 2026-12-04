# Copyright Alexander Shapiro 2026
# SCRAPING GOOGLE SEARCH QUERIES FOR ANOTHERPEDIA BASED ON 10/21/26; DATA FROM PAST 16 MONTHS

# Imports
import csv
from datetime import date, timedelta
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

# Set up site and query details
SITE_URL = "sc-domain:anotherpedia.com"
START_DATE = (date.today() - timedelta(days=480)).isoformat()
END_DATE = (date.today() - timedelta(days=3)).isoformat()
SEARCH_TYPE = "web"
OUTPUT_FILE = "gsc_pages_queries.csv"
SCOPES = ["https://www.googleapis.com/auth/webmasters.readonly"]
ROW_LIMIT = 25000 # I don't want Google knocking on my door :pray:

# Gets the GSC service
def get_service():
    flow = InstalledAppFlow.from_client_secrets_file("client_secret.json", SCOPES)
    creds = flow.run_local_server(port=0)  # Sign-in to allow query
    return build("searchconsole", "v1", credentials=creds)

# Gets all the available rows
def fetch_all_rows(service):
    rows = []
    start_row = 0
    while True:
        body = {
            "startDate": START_DATE,
            "endDate": END_DATE,
            "dimensions": ["page", "query"],
            "type": SEARCH_TYPE,
            "rowLimit": ROW_LIMIT,
            "startRow": start_row,
        }
        response = (
            service.searchanalytics().query(siteUrl=SITE_URL, body=body).execute()
        )
        batch = response.get("rows", [])
        rows.extend(batch)
        print(f"Fetched {len(rows)} rows")
        if len(batch) < ROW_LIMIT:
            break
        start_row += ROW_LIMIT
    return rows

# Gets the servies and rows from the service
service = get_service()
rows = fetch_all_rows(service)

# Write it to the CSV
with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["page", "query", "clicks", "impressions", "ctr", "position"])
    for r in rows:
        page, query = r["keys"]
        writer.writerow(
            [page, query, r["clicks"], r["impressions"],
                round(r["ctr"], 4), round(r["position"], 2)]
        )

print(f"Got {len(rows)} rows for {OUTPUT_FILE}")
