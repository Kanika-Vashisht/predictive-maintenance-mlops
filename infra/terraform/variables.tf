variable "region" {
  description = "AWS region (Frankfurt by default)"
  type        = string
  default     = "eu-central-1"
}

variable "project" {
  description = "Name prefix for all resources"
  type        = string
  default     = "rul-turbofan"
}

variable "image_tag" {
  description = "Tag of the API image in ECR"
  type        = string
  default     = "latest"
}

variable "model_prefix" {
  description = "Folder in the bucket that holds model.joblib and metadata.json"
  type        = string
  default     = "fd001/latest"
}

variable "desired_count" {
  description = "Number of running API tasks. Set to 0 to stop paying for compute."
  type        = number
  default     = 1
}

variable "allowed_cidrs" {
  description = "Who can reach the API. Narrow this to your own IP for demos."
  type        = list(string)
  default     = ["0.0.0.0/0"]
}
