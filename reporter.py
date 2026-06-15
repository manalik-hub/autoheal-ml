def create_report(info):

    report = f"""
AUTOHEAL REPORT

Rows: {info['rows']}
Columns: {info['columns']}

Missing Values Found:
{info['missing_values']}

Duplicate Rows:
{info['duplicates']}

Categorical Columns:
{info['categorical_columns']}
"""

    return report