# Kestra + GMI Cloud demo

This branch runs two Kestra flows against GMI Cloud in GitHub Actions, so the Kestra + GMI tutorial uses real
output. Each run commits its outputs, logs and screenshots to `runs/<run id>/`.

- `flows/chat_completion_gmi_cloud.yaml`: one chat completion through Kestra's OpenAI provider pointed at GMI Cloud.
- `flows/gmi-cloud-release-notes-from-merged-prs.yaml`: drafts release notes from a repository's merged pull requests.

It needs the `GMI_API_KEY` repository secret. The release-notes flow runs as a dry run, so it never opens an issue.
