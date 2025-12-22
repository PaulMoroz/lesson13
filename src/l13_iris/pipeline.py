import sagemaker
from sagemaker.session import Session
from sagemaker.processing import (
    ScriptProcessor,
    ProcessingInput,
    ProcessingOutput,
)
from sagemaker.workflow.steps import ProcessingStep
from sagemaker.workflow.pipeline import Pipeline
from sagemaker.workflow.conditions import ConditionGreaterThanOrEqualTo
from sagemaker.workflow.condition_step import ConditionStep, JsonGet
from sagemaker.workflow.parameters import ParameterFloat
from sagemaker.workflow.model_step import ModelStep
from sagemaker.model import Model
from sagemaker import image_uris

ROLE_ARN = "arn:aws:iam::718460151296:role/service-role/AmazonSageMaker-ExecutionRole-20251216T230986"


def get_pipeline(pipeline_name="iris-pipeline"):
    session = Session()
    region = session.boto_region_name
    bucket = session.default_bucket()

    # ------------------
    # IMAGE
    # ------------------
    image_uri = image_uris.retrieve(
        framework="sklearn",
        region=region,
        version="1.2-1",
        image_scope="training",
    )

    processor = ScriptProcessor(
        image_uri=image_uri,
        command=["python3"],
        instance_type="ml.t3.medium",
        instance_count=1,
        role=ROLE_ARN,
        sagemaker_session=session,
    )

    accuracy_threshold = ParameterFloat(
        name="AccuracyThreshold",
        default_value=0.90,
    )

    # ======================
    # STEP 1 — PREPROCESS
    # ======================
    preprocess_step = ProcessingStep(
        name="Preprocess",
        processor=processor,
        code="preprocess.py",
        job_arguments=[
            "--output-dir", "/opt/ml/processing/output"
        ],
        outputs=[
            ProcessingOutput(
                source="/opt/ml/processing/output",
                destination=f"s3://{bucket}/iris/processed",
                output_name="processed_data",
            )
        ],
    )

    # ======================
    # STEP 2 — TRAIN
    # ======================
    train_step = TrainingStep(
        name="Train",
        processor=sklearn.estimator.Estimator(
            image_uri=image_uri,
            role=ROLE_ARN,
            instance_type="ml.t3.medium",
            instance_count=1,
            sagemaker_session=session,
        ),
        code="train.py",
        inputs=[
            ProcessingInput(
                source=preprocess_step.properties
                .ProcessingOutputConfig
                .Outputs["processed_data"]
                .S3Output.S3Uri,
                destination="/opt/ml/processing/input",
            )
        ],
        job_arguments=[
            "--train-dir", "/opt/ml/processing/input/train",
            "--model-dir", "/opt/ml/processing/output",
        ],
        outputs=[
            ProcessingOutput(
                source="/opt/ml/processing/output",
                destination=f"s3://{bucket}/iris/model",
                output_name="model_artifacts",
            )
        ],
    )

    # ======================
    # STEP 3 — EVALUATE
    # ======================
    evaluate_step = ProcessingStep(
        name="Evaluate",
        processor=processor,
        code="evaluate.py",
        inputs=[
            ProcessingInput(
                source=train_step.properties
                .ProcessingOutputConfig
                .Outputs["model_artifacts"]
                .S3Output.S3Uri,
                destination="/opt/ml/processing/model",
            ),
            ProcessingInput(
                source=preprocess_step.properties
                .ProcessingOutputConfig
                .Outputs["processed_data"]
                .S3Output.S3Uri,
                destination="/opt/ml/processing/data",
            ),
        ],
        outputs=[
            ProcessingOutput(
                source="/opt/ml/processing/output",
                destination=f"s3://{bucket}/iris/metrics",
                output_name="evaluation",
            )
        ],
    )

    # ======================
    # STEP 4 — REGISTER MODEL (NEW API)
    # ======================
    model = Model(
        image_uri=image_uri,
        model_data=train_step.properties
        .ProcessingOutputConfig
        .Outputs["model_artifacts"]
        .S3Output.S3Uri,
        role=ROLE_ARN,
        sagemaker_session=session,
    )

    register_step = ModelStep(
        name="RegisterModel",
        step_args=model.register(
            content_types=["text/csv"],
            response_types=["text/csv"],
            inference_instances=["ml.t3.medium"],
            transform_instances=["ml.m5.large"],
            model_package_group_name="IrisModelPackageGroup",
            approval_status="PendingManualApproval",
        ),
    )

    # ======================
    # CONDITION — QUALITY GATE
    # ======================
    condition_step = ConditionStep(
        name="AccuracyGate",
        conditions=[
            ConditionGreaterThanOrEqualTo(
                left=JsonGet(
                    step_name=evaluate_step.name,
                    property_file=evaluate_step.outputs[0].output_name,
                    json_path="classification_metrics.accuracy.value",
                ),
                right=accuracy_threshold,
            )
        ],
        if_steps=[register_step],
        else_steps=[],
    )

    # ======================
    # PIPELINE
    # ======================
    return Pipeline(
        name=pipeline_name,
        parameters=[accuracy_threshold],
        steps=[
            preprocess_step,
            train_step,
            evaluate_step,
            condition_step,
        ],
        sagemaker_session=session,
    )


if __name__ == "__main__":
    pipeline = get_pipeline()
    pipeline.upsert(role_arn=ROLE_ARN)
    execution = pipeline.start()
    print("Pipeline execution ARN:", execution.arn)