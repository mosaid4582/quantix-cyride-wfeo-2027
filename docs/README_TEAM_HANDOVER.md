Intelligent Transport System — Data Engineering Handover
World Engineering Day Hackathon 2027
Challenge 3: Smart, Digital and Data-Driven Transport
Status: Data engineering and final dataset validation completed
1. Project objective
Our project aims to help public transport operators identify potential unmet passenger demand, anticipate crowding and allocate transport capacity more effectively. The proposed system combines historical transport data, machine learning, independent passenger-counting sensors and an operator dashboard.
2. What data did we initially have?
We obtained historical public bus transport data from CyRide in Ames, Iowa, United States, covering October 2021 to March 2023.


Dataset
	Description
	APC (Automatic Passenger Counting)
	9,308,240 raw records across 18 monthly CSV files. Contains passenger boardings, alightings, vehicle occupancy, capacity, actual arrival and departure times, and transport identifiers.
	GTFS (General Transit Feed Specification)
	Three schedule feeds containing planned bus routes, stops, timetables, geographical coordinates and service calendars.
	codebook.csv
	Explains the original APC columns.
	README.md (original source)
	Explains the source data, collection methodology and limitations.
	

APC tells us what was recorded during transport operations, while GTFS tells us what services were planned. Combining them allows us to analyse passenger activity, crowding, service frequency and differences between planned and observed operations.
3. Why did we process the data?
The original datasets were not immediately suitable for machine learning or dashboard development. They contained duplicate records, inconsistent passenger measurements, missing identifiers and differences in route identifiers and timestamp formats. Individual stop observations also needed to be converted into hourly information.


Data engineering was necessary to improve consistency, avoid potential double-counting, integrate the two sources and produce usable datasets for the team.
4. How did we get to the final datasets?
Stage
	Work completed
	Result
	1. Inspection and quality audit
	Examined the raw data and identified quality issues.
	9,308,240 raw APC records audited.
	2. Cleaning and standardisation
	Removed duplicates, standardised identifiers and timestamps, and classified measurement quality.
	9,298,148 records retained; 10,092 duplicates removed.
	3. APC–GTFS integration
	Connected observed bus stop events to the appropriate scheduled services.
	97.70% matching rate; 9,051,290 high-confidence APC observations.
	4. Service supply engineering
	Calculated scheduled and observed visits, headways, coverage and capacity indicators. Selected representative observations to avoid potential double-counting.
	9,940,255 scheduled visits; 8,930,188 unique observed scheduled visits; 89.84% observation coverage.
	5. Hourly aggregation
	Combined passenger activity, occupancy, capacity and service supply by route, stop, date and hour.
	3,585,157 hourly records.
	6. Historical feature engineering
	Created forecasting inputs, prediction targets and chronological ML splits.
	ML-ready dataset and predictor allowlist.
	7. Final validation and export
	Checked dataset integrity, target consistency and chronological splits, then exported the handover.
	All 18 months passed the implemented validation checks.
	

For example, if four buses visit the same stop on the same route between 07:00 and 08:00, recording 15, 20, 10 and 8 boardings, the hourly dataset represents those observations as 53 recorded boardings, together with occupancy, capacity and service indicators. This is an illustrative example, not an actual CyRide result.
5. What does the handover contain?
Deliverable
	Purpose
	Primary user
	Machine learning datasets
	Prepared hourly records with forecasting inputs and targets for predicting boardings, occupancy and crowding risk.
	Mohamed / ML team
	Dashboard datasets
	Historical passenger activity, occupancy, capacity, scheduled and observed services, headways and coverage for charts, maps and operational monitoring.
	Design and backend teams
	Historical forecasting features
	Information from previous hours, days and weeks, historical averages and known schedules that helps models predict future activity.
	ML team
	Training, validation and testing splits
	Separate periods for learning, tuning and independently evaluating models. Identified by the ml_split column.
	ML team
	Predictor allowlist
	Identifies permitted forecasting inputs to help prevent data leakage (using information unavailable at prediction time).
	ML team
	Documentation and validation reports
	Explain dataset structure, usage, quality checks and file integrity.
	Entire team
	Machine learning targets
* target_recorded_boardings: number of recorded passenger boardings during an hour.
* target_max_occupancy_pct: maximum recorded vehicle occupancy percentage during an hour.
* target_high_crowding: whether at least one eligible vehicle observation reached 85% occupancy or higher during the hour.


Historical features are model inputs; targets are the outcomes the model learns to predict. For example, yesterday's boardings and today's published schedule may help predict today's boardings, but today's actual boardings cannot be used as an input to predict themselves.
Chronological dataset splits
Split
	Period
	Hourly records
	Purpose
	Training
	Oct 2021 – Sep 2022
	2,339,252
	Learn patterns and fit models.
	Validation
	Oct 2022 – Dec 2022
	618,390
	Compare models, tune settings and select thresholds.
	Testing
	Jan 2023 – Mar 2023
	627,515
	Evaluate the final selected model.
	

Use the provided chronological split rather than randomly splitting the data. Use the predictor allowlist and target eligibility indicators. Fit preprocessing and resampling only on training data; do not tune models on the test set.
6. Handover folder structure
handover/
├── ml/                       # 18 monthly ML Parquet datasets
├── dashboard/                # 18 monthly dashboard Parquet datasets
├── documentation/
│   ├── predictor_allowlist.csv
│   ├── ml_schema.csv
│   ├── dashboard_schema.csv
│   ├── validation_checks.csv
│   ├── monthly_final_validation.csv
│   └── final_split_summary.csv
├── manifest.csv              # File information and checksums
├── README.md                 # Existing technical instructions
└── README_TEAM_HANDOVER.md   # This overview

The original exported package contains 44 files and is approximately 113.51 MiB (reported as MB by PowerShell), before adding this overview. Parquet is used to keep the datasets compact and efficient to query. The schema files describe column names and data types; the technical README provides additional usage instructions.
7. Final dataset results
Indicator
	Result
	Study period
	18 months
	Recorded passenger boardings
	5,671,597
	Final hourly records
	3,585,157
	Eligible boarding prediction targets
	3,303,456
	Eligible occupancy prediction targets
	3,055,001
	Eligible crowding classification targets
	3,055,001
	Positive hourly crowding targets
	7,452
	Duplicate hourly keys
	0
	Negative observed headways
	0
	Final monthly validation
	18/18 passed
	8. How the team should use the handover
* Machine learning: Develop historical baselines and improved forecasting models. Use MAE/RMSE for regression and precision, recall, F1 and PR-AUC for crowding classification. Crowding is rare (approximately 0.244% of eligible targets), so accuracy alone is misleading.
* Design: Use the dashboard datasets to visualise demand patterns, peak hours, crowding hotspots, capacity and service reliability. Clearly distinguish missing observations from zero passenger activity.
* Electrical: Develop and test independent waiting-passenger counting hardware. The historical data provides operational context but does not replace local sensor measurements or ground-truth testing.
* Backend: Develop APIs, integrate trained models and sensor data, implement capacity allocation logic and connect the dashboard to the decision-support system.
9. Important limitations and engineering assumptions
* Recorded boardings represent served demand, not the total number of passengers wanting to travel. Actual unmet demand cannot be directly determined from the historical APC dataset alone.
* Unobserved scheduled visits are not confirmed cancellations. Missing passenger measurements must not be interpreted as zero demand.
* The 85% crowding threshold and two-hour historical reporting buffer are project assumptions, not verified operator standards. Historical forecasting features reset across schedule feeds.
* The project is developed and evaluated as a case study using public bus transport data from CyRide in Ames, Iowa, United States. The architecture is city-agnostic and can be adapted to other transit networks with GTFS schedules and passenger-counting data after local retraining and validation.
* Final validation confirms that the implemented dataset checks passed; it does not establish forecasting accuracy, hardware performance or real-world impact.
10. Next steps
The data engineering pipeline is complete. The team can now proceed with exploratory data analysis, machine learning development, dashboard development, hardware testing, backend integration and evaluation of transport capacity recommendations.


Our objective is to turn historical transport data into predictive intelligence and combine it with independent waiting-passenger measurements to support better transport allocation decisions.