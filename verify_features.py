import wrds
db = wrds.Connection()

# Sector data lives in fisd_mergedissuer (note the trailing 'r')
print("\n-- fisd_mergedissuer columns --")
d = db.describe_table('fisd', 'fisd_mergedissuer')
print(d[['name', 'type', 'comment']].to_string())

# CRSP daily stock file — for issuer equity returns
print("\n-- crsp.dsf columns (first 20) --")
d2 = db.describe_table('crsp', 'dsf')
print(d2[['name', 'type', 'comment']].head(20).to_string())

# CRSP stocknames — has cusip/permno mapping
print("\n-- crsp.stocknames columns --")
d3 = db.describe_table('crsp', 'stocknames')
print(d3[['name', 'type', 'comment']].head(20).to_string())
