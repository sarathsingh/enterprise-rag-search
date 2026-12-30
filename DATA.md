# Data

The company in this project is fictional. The documents are real and public. They are not stored in this repository; `python scripts/get_data.py` downloads them to `~/.ai-portfolio/vidore`, or to the folder in the `RAG_SOURCE` environment variable.

| Department | Documents | Source and terms |
|---|---|---|
| Maintenance | US Air Force technical manuals | Approved for public release, distribution unlimited |
| HR | European Union employment reports | CC BY 4.0 |
| Finance | 2024 annual reports of four US banks | Public filings with the SEC |

The questions, reference answers and page labels come from [ViDoRe V3](https://huggingface.co/collections/vidore/vidore-benchmark-v3-690b14a55d13035cef73e680) by Illuin Technology, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This project uses the English questions for 28 of the documents. People, roles and permissions are invented.

The README also shows part of one table (page 179) from the *Annual Report on Intra-EU Labour Mobility, 2024 edition*, European Commission, CC BY 4.0, cropped to the heading and one row. The demo screenshot shows single pages from the Citigroup and JPMorgan Chase filings.
