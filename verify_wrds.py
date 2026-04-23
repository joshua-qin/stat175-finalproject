import wrds

db = wrds.Connection()

# Full column list for fisd_mergedissue
desc = db.describe_table('fisd', 'fisd_mergedissue')
print(f"\n-- fisd_mergedissue: {len(desc)} columns total --")
needed = ['complete_cusip', 'coupon', 'bond_type', 'callable', 'putable',
          'redeemable', 'currency_code']
for col in needed:
    hit = desc[desc.name == col]
    print(f"  {col}: {'FOUND' if len(hit) else 'MISSING'}")

print("\n-- All fisd_mergedissue columns containing 'call', 'put', 'cusip', 'coupon', 'bond' --")
print(desc[desc.name.str.contains('call|put|cusip|coupon|bond', case=False, regex=True)]
      [['name', 'type', 'comment']].to_string())

# Rating tables — which one to use?
for tbl in ['fisd_ratings', 'fisd_rating', 'fisd_rating_hist']:
    try:
        d = db.describe_table('fisd', tbl)
        print(f"\n-- {tbl}: {len(d)} cols --")
        print(d[['name', 'type', 'comment']].to_string())
    except Exception as e:
        print(f"{tbl}: error {e}")

# Sample a few rating values to confirm rating_type codes
print("\n-- Sample rating_type values --")
sample = db.raw_sql("SELECT DISTINCT rating_type FROM fisd.fisd_ratings LIMIT 20")
print(sample)
