data "aws_ami" "al2023" {
  most_recent = true
  owners      = ["amazon"]

  filter {
    name   = "name"
    values = ["al2023-ami-2023*-x86_64"]
  }

  filter {
    name   = "virtualization-type"
    values = ["hvm"]
  }
}

data "aws_vpc" "default" {
  default = true
}

resource "aws_cloudwatch_log_group" "api" {
  name              = "/aws/ec2/${var.project_name}-${var.environment}-api"
  retention_in_days = var.log_retention_days
}

resource "aws_cloudwatch_log_group" "mlflow" {
  name              = "/aws/ec2/${var.project_name}-${var.environment}-mlflow"
  retention_in_days = var.log_retention_days
}

resource "aws_security_group" "api" {
  name        = "${var.project_name}-${var.environment}-api-sg"
  description = "Minimal ingress for MLForge FastAPI endpoint; SSH, MLflow (5000), and DB (5432) remain closed."
  vpc_id      = data.aws_vpc.default.id

  ingress {
    description = "MLForge FastAPI HTTP port (Phase 6 direct EC2 HTTP limitation documented)"
    from_port   = var.api_port
    to_port     = var.api_port
    protocol    = "tcp"
    cidr_blocks = [var.allowed_api_cidr]
  }

  egress {
    description = "Outbound HTTPS for ECR pulls, S3 artifacts, CloudWatch logs, and SSM"
    from_port   = 443
    to_port     = 443
    protocol    = "tcp"
    cidr_blocks = ["0.0.0.0/0"]
  }

  egress {
    description = "Outbound HTTP for Amazon Linux package mirrors"
    from_port   = 80
    to_port     = 80
    protocol    = "tcp"
    cidr_blocks = ["0.0.0.0/0"]
  }
}

resource "aws_instance" "api" {
  ami                    = data.aws_ami.al2023.id
  instance_type          = var.instance_type
  iam_instance_profile   = aws_iam_instance_profile.ec2.name
  vpc_security_group_ids = [aws_security_group.api.id]

  metadata_options {
    http_endpoint = "enabled"
    http_tokens   = "required"
  }

  root_block_device {
    volume_type           = "gp3"
    volume_size           = var.root_volume_size
    encrypted             = true
    delete_on_termination = true
  }

  user_data_base64 = base64encode(templatefile("${path.module}/user_data.sh.tftpl", {
    aws_region         = var.aws_region
    s3_bucket          = aws_s3_bucket.artifacts.bucket
    ecr_repository_url = aws_ecr_repository.api.repository_url
    api_log_group      = aws_cloudwatch_log_group.api.name
    mlflow_log_group   = aws_cloudwatch_log_group.mlflow.name
    model_name         = var.model_name
    model_alias        = var.model_alias
    api_port           = var.api_port
  }))

  tags = {
    Name = "${var.project_name}-${var.environment}-api"
  }
}
