use std::collections::{BTreeMap, HashMap};
use std::num::NonZeroU64;
use std::sync::Arc;

use arrow_array::{Int32Array, Int64Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema as ArrowSchema, SchemaRef};
use datafusion::catalog::TableProvider;
use datafusion::datasource::{MemTable, provider_as_source};
use datafusion::execution::context::SessionState;
use datafusion::logical_expr::{LogicalPlan, LogicalPlanBuilder, col, lit};
use object_store::ObjectStoreExt as _;
use object_store::path::Path;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use rstest::rstest;

use super::WriteBuilder;
use crate::DeltaTable;
use crate::delta_datafusion::DeltaSessionContext;
use crate::kernel::Action;
use crate::logstore::get_actions;
use crate::protocol::SaveMode;
use crate::test_utils::TestResult;

const PARTITIONS: i64 = 3;
const BATCHES: i64 = 40;
const BATCH_STEP: i64 = 50;
const ROWS: i64 = BATCH_STEP * BATCHES * (BATCHES + 1) / 2;

fn schema() -> SchemaRef {
    Arc::new(ArrowSchema::new(vec![
        Field::new("k", DataType::Int64, false),
        Field::new("p", DataType::Int32, false),
        Field::new("v", DataType::Int64, false),
    ]))
}

fn batch(keys: impl IntoIterator<Item = i64>) -> RecordBatch {
    let keys: Vec<i64> = keys.into_iter().collect();
    let partitions = Int32Array::from_iter_values(keys.iter().map(|k| (k % PARTITIONS) as i32));
    // noise so the files actually reach the target size
    let noise = Int64Array::from_iter_values(
        keys.iter()
            .map(|k| k.wrapping_mul(2_654_435_761) ^ (k >> 3)),
    );
    RecordBatch::try_new(
        schema(),
        vec![
            Arc::new(Int64Array::from(keys)),
            Arc::new(partitions),
            Arc::new(noise),
        ],
    )
    .unwrap()
}

fn growing_batches(key: impl Fn(i64) -> i64) -> Vec<RecordBatch> {
    let mut next = 0;
    (1..=BATCHES)
        .map(|i| {
            let rows = i * BATCH_STEP;
            let batch = batch((next..next + rows).map(&key));
            next += rows;
            batch
        })
        .collect()
}

fn session_with_target_partitions(target_partitions: usize) -> Arc<SessionState> {
    let overrides = HashMap::from([(
        "datafusion.execution.target_partitions".to_string(),
        target_partitions.to_string(),
    )]);
    Arc::new(
        DeltaSessionContext::new_with_session_overrides(&overrides)
            .unwrap()
            .state(),
    )
}

fn write_growing_batches(session: &Arc<SessionState>, partitioned: bool) -> WriteBuilder {
    let builder = DeltaTable::new_in_memory()
        .write(growing_batches(|n| n))
        .with_session_state(session.clone());
    if partitioned {
        builder.with_partition_columns(["p"])
    } else {
        builder
    }
}

fn scan_partitions(partitions: Vec<Vec<RecordBatch>>) -> TestResult<LogicalPlan> {
    let source: Arc<dyn TableProvider> = Arc::new(MemTable::try_new(schema(), partitions)?);
    Ok(LogicalPlanBuilder::scan("source", provider_as_source(source), None)?.build()?)
}

#[derive(Debug)]
struct WrittenFile {
    partition: Option<String>,
    keys: Vec<i64>,
}

async fn written_files(table: &DeltaTable) -> TestResult<Vec<WrittenFile>> {
    let version = table.version().ok_or("the table has no version")?;
    let commit = table
        .log_store()
        .read_commit_entry(version)
        .await?
        .ok_or("the latest commit is missing")?;
    let store = table.log_store().object_store();
    let mut files = Vec::new();
    for action in get_actions(version, &commit)? {
        let Action::Add(add) = action else {
            continue;
        };
        let data = store
            .get(&Path::from_url_path(&add.path)?)
            .await?
            .bytes()
            .await?;
        // read parquet directly, a DataFusion scan could reorder the rows
        let mut keys = Vec::new();
        for batch in ParquetRecordBatchReaderBuilder::try_new(data)?.build()? {
            let batch = batch?;
            let column = batch
                .column_by_name("k")
                .and_then(|column| column.as_any().downcast_ref::<Int64Array>())
                .ok_or("the data file has no Int64 column `k`")?;
            keys.extend(column.values().iter().copied());
        }
        files.push(WrittenFile {
            partition: add.partition_values.get("p").cloned().flatten(),
            keys,
        });
    }
    Ok(files)
}

fn assert_input_order(
    files: &[WrittenFile],
    expected: impl IntoIterator<Item = i64>,
    partitioned: bool,
) {
    let mut expected_by_partition: BTreeMap<Option<String>, Vec<i64>> = BTreeMap::new();
    for key in expected {
        let partition = partitioned.then(|| (key % PARTITIONS).to_string());
        expected_by_partition
            .entry(partition)
            .or_default()
            .push(key);
    }

    let mut files_by_partition: BTreeMap<Option<String>, Vec<&WrittenFile>> = BTreeMap::new();
    for file in files {
        assert!(!file.keys.is_empty(), "a data file without rows was added");
        files_by_partition
            .entry(file.partition.clone())
            .or_default()
            .push(file);
    }

    assert_eq!(
        files_by_partition.keys().collect::<Vec<_>>(),
        expected_by_partition.keys().collect::<Vec<_>>(),
        "partitions of the written files"
    );
    for (partition, mut files) in files_by_partition {
        files.sort_by_key(|file| file.keys[0]);
        let written: Vec<i64> = files.iter().flat_map(|file| file.keys.clone()).collect();
        assert_eq!(
            written, expected_by_partition[&partition],
            "rows of partition {partition:?}, files in the order of their first key"
        );
    }
}

#[rstest]
#[case::unpartitioned(false)]
#[case::partitioned(true)]
#[tokio::test]
async fn test_preserve_order_keeps_input_order(#[case] partitioned: bool) -> TestResult {
    let session = session_with_target_partitions(4);

    //  DataFusion splits the one-partition MemTable into streams that start with the
    // largest batches, so without the option this input is written out of order.
    let unordered = write_growing_batches(&session, partitioned).await?;
    assert!(
        written_files(&unordered)
            .await?
            .iter()
            .any(|file| !file.keys.is_sorted())
    );

    let ordered = write_growing_batches(&session, partitioned)
        .with_preserve_order(true)
        .with_target_file_size(NonZeroU64::new(64 * 1024))
        // file size is only checked once per write batch
        .with_write_batch_size(256)
        .await?;
    let files = written_files(&ordered).await?;
    let mut files_per_partition: BTreeMap<Option<String>, usize> = BTreeMap::new();
    for file in &files {
        *files_per_partition
            .entry(file.partition.clone())
            .or_default() += 1;
    }
    assert!(
        files_per_partition.values().all(|files| *files > 1),
        "expected several files per partition, got {files_per_partition:?}"
    );
    assert_input_order(&files, 0..ROWS, partitioned);
    Ok(())
}

#[tokio::test]
async fn test_preserve_order_keeps_a_sort_in_the_input_plan() -> TestResult {
    // The source is in desc key order, so the files are asc only if the sort is
    // still executed.
    let partitions = (0..4)
        .map(|partition| vec![batch((0..4_000).rev().filter(|key| key % 4 == partition))])
        .collect();
    let sorted = LogicalPlanBuilder::new(scan_partitions(partitions)?)
        .sort(vec![col("k").sort(true, false)])?
        .build()?;

    let table = DeltaTable::new_in_memory()
        .write(vec![])
        .with_input_plan(sorted)
        .with_preserve_order(true)
        .await?;

    assert_input_order(&written_files(&table).await?, 0..4_000, false);
    Ok(())
}

#[tokio::test]
async fn test_preserve_order_rejects_an_input_with_several_partitions() -> TestResult {
    let plan = scan_partitions(vec![vec![batch(0..10)], vec![batch(10..20)]])?;

    let err = DeltaTable::new_in_memory()
        .write(vec![])
        .with_input_plan(plan)
        .with_preserve_order(true)
        .await
        .expect_err("an input with two partitions has no single order");

    let message = err.to_string();
    assert!(
        message.contains("preserve_order") && message.contains("2 partitions"),
        "unexpected error: {message}"
    );
    Ok(())
}

#[tokio::test]
async fn test_preserve_order_rejects_overwrite_with_a_data_predicate() -> TestResult {
    let table = DeltaTable::new_in_memory()
        .write(vec![batch(0..100)])
        .await?;

    // No existing rows match, so it's only the predicate that fails this
    let err = table
        .write(vec![batch(1_000..1_100)])
        .with_save_mode(SaveMode::Overwrite)
        .with_replace_where(col("k").gt_eq(lit(1_000_i64)))
        .with_preserve_order(true)
        .await
        .expect_err("a data predicate cannot keep the input order");

    let message = err.to_string();
    assert!(
        message.contains("preserve_order") && message.contains("k >= 1000"),
        "unexpected error: {message}"
    );
    Ok(())
}

#[tokio::test]
async fn test_preserve_order_allows_overwrite_with_a_partition_predicate() -> TestResult {
    let session = session_with_target_partitions(4);
    let table = write_growing_batches(&session, true).await?;

    // New rows for partition p = 1
    let replacement_key = |n: i64| n * PARTITIONS + 1;
    let table = table
        .write(growing_batches(replacement_key))
        .with_save_mode(SaveMode::Overwrite)
        .with_replace_where(col("p").eq(lit(1_i32)))
        .with_session_state(session)
        .with_preserve_order(true)
        .await?;

    // Checks that no other partition got a file.
    assert_input_order(
        &written_files(&table).await?,
        (0..ROWS).map(replacement_key),
        true,
    );
    Ok(())
}
