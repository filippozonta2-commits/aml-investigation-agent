# Databricks landing

Run the first cell of 00_landing.sql in a Unity Catalog workspace with permission to create a schema and managed volume. Replace workspace with your writable catalog throughout if needed. Upload original SAML-D.csv and country_risk.csv into the raw volume root. Run the remaining cells separately. Expect 9,504,852 rows, 9,873 positives, zero invalid labels and amounts, and a nonempty country file.

This stage creates no tables. Preserve CSV order for the product-specific batch 1 IDs. Keep source data and credentials outside Git.
