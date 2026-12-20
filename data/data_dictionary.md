# Data Dictionary — UCI Online Retail

Generated from `models/data_dictionary.json` by the project pipeline and `src/genai_assistant.generate_data_dictionary_markdown`.

| Variable | Role | Type | Unit | Raw Missing | Allowed Values / Notes |
|---|---|---|---|---:|---|
| `InvoiceNo` | Identifier | Nominal (String) | N/A | 0 | 6-digit integer string; prefix 'C' denotes cancellation (removed in cleaning) |
| `StockCode` | Item ID | Nominal (String) | N/A | 0 | 5-digit product code with optional letter suffix (regex ^\d{5}[A-Za-z]*$) |
| `Description` | Text Feature | Text (String) | N/A | 1,454 | Non-empty uppercase English product name |
| `Quantity` | Numeric Feature | Discrete Integer | Units per line item | 0 | Positive integers (>0); winsorized at 99.5th pct (200) for feature aggregation |
| `InvoiceDate` | Temporal Index | Datetime (Timestamp) | YYYY-MM-DD HH:MM:SS | 0 | 2010-12-01 08:26:00 to 2011-12-09 12:50:00 |
| `UnitPrice` | Numeric Feature | Continuous Float | GBP (£) | 0 | Positive float (>0); winsorized at 99.5th pct (£16.95) for feature aggregation |
| `CustomerID` | User ID | Nominal (Integer ID) | N/A | 135,080 | 5-digit integer customer identifier (non-null required for personalization) |
| `Country` | Sensitive / Geographic Attribute | Nominal (String) | N/A | 0 | 37 countries (89.2% United Kingdom, 10.8% International) |
| `TotalPrice` | Derived Feature | Continuous Float | GBP (£) | 0 | Quantity * UnitPrice (> 0) |
| `Target (y)` | Supervised Label | Binary Integer | {0, 1} | 0 | 1 = user purchased candidate item in future target window; 0 = not purchased |