# Copyright Alexander Shapiro 2026
# SCRAPING ANOTHERPEDIA GITHUB BASED ON 10/21/26

# Config
path_to_anotherpedia_folder = "./Anotherpedia"

# Imports
import csv
from pathlib import Path
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning
import warnings

# Stop false XML flag when reading HTML files
warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

# Get the folder of HTML files
html_folder_string = path_to_anotherpedia_folder + "/docs/html"
path_to_html_folder = Path(html_folder_string)
html_files = [f.name for f in path_to_html_folder.iterdir() if f.is_file()]

# Get the PAGESTORAGE data from the pages.js file for the page dates
path_to_pages_js = Path(path_to_anotherpedia_folder + "/docs/scripts/pages.js")
pages_js = path_to_pages_js.read_text(encoding="utf-8")

# Finds the date field 
def page_date(key):
    start = pages_js.find(f'"{key}": {{')
    if start == -1:
        return "" 

    marker = 'date: "'
    date_start = pages_js.find(marker, start)
    if date_start == -1:
        return ""

    date_start += len(marker)
    date_end = pages_js.find('"', date_start)
    return pages_js[date_start:date_end]


# Set up data for CSV
fields = ["html_title", "raw_title", "title", "content", "date"]
data = []

# Read all the data of the HTML files
for file_key in html_files:
    # Set up variables for parsing
    file_path = html_folder_string + "/" + file_key
    html_rt = ""
    html_t = ""
    html_c = ""
    pjs_d = ""

    # Reads the HTML file
    with open(file_path, "r", encoding="utf-8") as soup_file:
        soup = BeautifulSoup(soup_file.read(), "html.parser")
        x_page_title = soup.find("meta", attrs={"name": "x-page-title"})
        html_rt = x_page_title["content"] if x_page_title and x_page_title.get("content") else ""

        # If there is no x-page-title, the HTML file is invalid (old; don't use)
        if html_rt == "":
            continue

        # If it's valid, also read out the title and content from the HTML file
        og_title = soup.find("meta", attrs={"property": "og:title"})
        html_t = og_title["content"] if og_title and og_title.get("content") else ""

        body_div = soup.body.find("div")
        html_c = body_div.get_text()

        # Read out the date from the pages.js file
        pjs_d = page_date(html_rt)

        # If there is no date, the HTML file is no longer referenced by pages.js (old; don't use)
        if pjs_d == "":
            continue

    # Add the new data to the dictionary
    data.append(dict(html_title = file_key, raw_title = html_rt, title = html_t, content = html_c, date = pjs_d))

# Write all the data to the CSV
with open('anotherpedia_page_data.csv', 'w', newline='', encoding='utf-8') as file:
    writer = csv.DictWriter(file, fieldnames=fields)
    writer.writeheader() # Writes the header
    writer.writerows(d for d in data if d["html_title"].endswith(".html")) # Fills in the rest of the data, filters broken entries
