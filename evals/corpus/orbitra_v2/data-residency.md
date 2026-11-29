# Data residency

## Regions

Workspaces can be hosted in us-east (Virginia), eu-central (Frankfurt) or ap-southeast (Singapore). The ap-southeast region is available only on the Enterprise plan.

## Choosing a region

The region is chosen when the workspace is created and cannot be changed afterwards. To move data to another region, create a new workspace in that region and ingest the data again.

## What stays in the region

Raw events, aggregated reports and backups never leave the workspace's region. Billing records and the list of members are stored in us-east for every workspace.

## Features that depend on region

AI Insights processes data in us-east only, so it is not available to workspaces in eu-central or ap-southeast. Snowflake data sharing is available in us-east and eu-central.
