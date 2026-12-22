# pems03_2001_2025: the full PEMS03 period (the same 25 years as the original paper's benchmark)

The benchmark `caches/` of EvoXXLTraffic PEMS03 (District 3), 2001–2025. For each year, the first 31 days with records (January 1–31 from 2002 on; March 4 – April 3 in 2001), at 5-minute intervals, 8,928 slots.
The file contents (keys and shapes) are described in [DATA_NOTES.md](DATA_NOTES.md).

## Download record

- Downloaded: 2026-12-17
- Source: Hugging Face `yind7/EvoXXLTraffic`, commit `05ce703928ca2934df80d1e678cd4d06f2d021c0`
- Verification: all 50 files match `SHA256SUMS`. To check again, run `sha256sum -c SHA256SUMS` in this folder.
- License: CC BY-NC 4.0 (see [licenses/](licenses/): the data license, the code license, the EvoXXLTraffic NOTICE and data card)

## Yearly overview

"Standardization shift" expresses each year's train-period mean and standard deviation relative to the 2001 baseline (mean 121.5, standard deviation 146.5).

|Year|Sensors|New|of which returning|Removed|Mean shift (in standard deviations)|Standard deviation ratio|
|---|---|---|---|---|---|---|
|2001|174|0|0|0|+0.00|1.00|
|2002|174|0|0|0|+0.16|1.04|
|2003|174|0|0|0|+0.34|1.03|
|2004|272|100|0|2|+0.45|1.21|
|2005|314|45|1|3|+0.36|1.16|
|2006|313|0|0|1|+0.37|1.16|
|2007|582|283|2|14|+0.03|1.02|
|2008|567|67|3|82|-0.06|0.93|
|2009|743|189|43|13|-0.05|0.89|
|2010|942|212|21|13|-0.12|0.80|
|2011|1018|93|4|17|-0.12|0.80|
|2012|1100|88|12|6|-0.14|0.78|
|2013|1179|99|8|20|-0.12|0.82|
|2014|1211|46|1|14|-0.16|0.80|
|2015|1254|45|0|2|-0.14|0.81|
|2016|1271|18|0|1|-0.16|0.80|
|2017|1277|26|3|20|-0.01|0.87|
|2018|1287|10|2|0|-0.06|0.87|
|2019|1247|53|0|93|-0.12|0.85|
|2020|1213|4|0|38|-0.09|0.87|
|2021|1297|171|12|87|-0.21|0.77|
|2022|1454|202|21|45|-0.15|0.84|
|2023|1640|230|19|44|-0.25|0.74|
|2024|1797|276|32|119|-0.27|0.75|
|2025|1859|131|23|69|-0.28|0.74|
