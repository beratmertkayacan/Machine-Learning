import pandas as pd

from src.dataset import split_by_time


def test_split_follows_time_and_drops_unlabeled():
    times = ["2015-03-31 23:59", "2015-04-01 00:00", "2016-06-30 23:59", "2016-07-01 00:00",
             "2016-09-30 23:59", "2016-10-01 00:00", "2016-12-31 23:59", "2016-12-31 23:59", "2017-01-01 00:00"]
    df = pd.DataFrame({"row": range(9), "timestamp": pd.to_datetime(times), "is_fraud": [0, 0, 1, 0, 1, 0, 1, None, 0]})
    train, valid, test = split_by_time(df)
    assert train["row"].tolist() == [1, 2]
    assert valid["row"].tolist() == [3, 4]
    assert test["row"].tolist() == [5, 6]
