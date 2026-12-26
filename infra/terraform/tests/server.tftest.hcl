# Runs with a pretend AWS: no account, no charges.
mock_provider "aws" {}

variables {
  alert_email = "owner@example.com"
  repo_url    = "https://example.com/clockbreak.git"
  git_ref     = "0123456789abcdef0123456789abcdef01234567"
}

run "safe_and_cheap" {
  command = apply

  assert {
    condition     = [for r in aws_security_group.web.ingress : r.from_port] == [80]
    error_message = "Only port 80 may be open."
  }
  assert {
    condition     = aws_instance.server.metadata_options[0].http_tokens == "required"
    error_message = "Instance metadata must need a token."
  }
  assert {
    condition     = aws_instance.server.credit_specification[0].cpu_credits == "standard"
    error_message = "Burst credits must not be billable."
  }
  assert {
    condition     = aws_instance.server.root_block_device[0].encrypted
    error_message = "The disk must be encrypted."
  }
  assert {
    condition = alltrue([
      for n in aws_budgets_budget.monthly.notification : n.subscriber_email_addresses == toset(["owner@example.com"])
    ]) && length(aws_budgets_budget.monthly.notification) == 2
    error_message = "Both budget alerts must reach the owner."
  }
  assert {
    condition     = strcontains(aws_instance.server.user_data, "checkout \"${var.git_ref}\"")
    error_message = "The server must run the pinned commit."
  }
}

run "refuses_a_missing_email" {
  command = plan
  variables { alert_email = "nobody" }
  expect_failures = [var.alert_email]
}

run "refuses_a_moving_branch" {
  command = plan
  variables { git_ref = "main" }
  expect_failures = [var.git_ref]
}
