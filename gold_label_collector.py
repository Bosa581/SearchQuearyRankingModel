# Copyright Alexander Shapiro 2026
 
# Config
path_to_data = "./Data"
output_path = "./gold_label_pairs.csv"
sample_size = 250
run_seed = 269
 
# Imports
import csv
import random
 
# Get data from the Anotherpedia CSV
page_titles = {}
 
with open(path_to_data + "/anotherpedia_page_data.csv", mode="r", encoding="utf-8") as file:
    reader = csv.DictReader(file)
 
    for row in reader:
        page_titles[row["html_title"]] = row["title"] # Maps the html file name to the page title
 
# Get data from the Google Search Console CSV
pairs = []
seen_pairs = set()
skipped_pairs = 0
 
with open(path_to_data + "/gsc_pages_queries_cleaned.csv", mode="r", encoding="utf-8") as file:
    reader = csv.DictReader(file)
 
    for row in reader:
        cleanedPage = (row["page"]).removeprefix("https://anotherpedia.com/html/")
        if (not cleanedPage.endswith(".html")):
            cleanedPage += ".html"
 
        if (not cleanedPage in page_titles): # Can't label a page without a title
            continue
 
        # Pages with and without .html become the same page, so make sure each pair is only added once
        pair = (cleanedPage, row["query"])
        if (pair in seen_pairs):
            continue
        seen_pairs.add(pair)
 
        pairs.append([cleanedPage, page_titles[cleanedPage], row["query"], ""])
 
# Take a random sample of the pairs
random.seed(run_seed)
sample = random.sample(pairs, min(sample_size, len(pairs)))
 
# Write the sample to the gold label CSV
with open(output_path, mode="w", encoding="utf-8", newline="") as file:
    writer = csv.writer(file)
 
    writer.writerow(["page", "title", "query", "gold label"])
    writer.writerows(sample)
 
# Print out results
print(f"Total unique pairs: {len(pairs)}")
print(f"Wrote {len(sample)} pairs to {output_path}")
