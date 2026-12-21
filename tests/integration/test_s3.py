import boto3

from moto import mock_aws


@mock_aws
def test_s3_download(tmp_path):

    s3 = boto3.client(
        "s3",
        region_name="us-east-1"
    )

    bucket = "test-review-bucket"

    s3.create_bucket(Bucket=bucket)

    s3.put_object(
        Bucket=bucket,
        Key="reviews.tsv",
        Body=b"review_id\tstar_rating\nR1\t5\n"
    )

    destination = tmp_path / "reviews.tsv"

    s3.download_file(
        bucket,
        "reviews.tsv",
        str(destination)
    )

    assert destination.exists()

    assert "R1\t5" in destination.read_text()
