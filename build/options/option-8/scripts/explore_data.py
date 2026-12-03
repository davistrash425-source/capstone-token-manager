import json
from collections import Counter
from router8.data import load_rows

def build_split_map( rows ):
    split_by_group = {}
    
    for row in rows:
        group = row["group"]
        if group not in split_by_group:
            split_by_group[group] = set()
        split_by_group[group].add( row["split"] )
        
    return split_by_group

def count_leaky_groups( splits_by_group ):
    count = 0
    for splits in splits_by_group.values():
        if len(splits) > 1:
            count += 1
    return count

def main():
    rows = load_rows()
            
    print( f"The amount of messages is {len(rows)}" )
    print( f"The first line is: {rows[0]['message']}" )

    tiers = Counter()
    for row in rows:
        tiers[row["tier"]] += 1
        
    print ( tiers )

    split = Counter()
    for row in rows:
        split[row["split"]] += 1
        
    print (split)

    train_tiers = Counter()
    for row in rows:
        if row["split"] == "train":
            train_tiers[row["tier"]] += 1
            
    val_tiers = Counter()
    for row in rows:
        if row["split"] == "val":
            val_tiers[row["tier"]] += 1
            
    test_tiers = Counter()
    for row in rows:
        if row["split"] == "test":
            test_tiers[row["tier"]] += 1

    print( train_tiers )
    print( val_tiers)
    print( test_tiers )
        
    splits_by_group = build_split_map(rows)
    print(splits_by_group["r0000"])
    print(splits_by_group["contrast-001"])
    print(len(splits_by_group))

    print( count_leaky_groups(splits_by_group) )

if __name__ == "__main__":
    main()