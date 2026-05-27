# MeowMood Repository Workflow

To maintain a clean repository structure, this project keeps separate README layouts for GitHub and Hugging Face Spaces.

## Branch Strategy

- **`main`**: Tracks the primary codebase and features. The `README.md` on this branch is clean and tailored for GitHub (no Hugging Face frontmatter metadata).
- **`hf-deploy`**: Tracks deployments to Hugging Face Spaces. On this branch, `README.md` contains only the Hugging Face metadata block required for Space initialization.

## Remote Push Instructions

Please do not push branches cross-remote:
- Push `main` to GitHub: `git push origin main`
- Push `hf-deploy` to Hugging Face Space: `git push hf hf-deploy:main`

## Workflow for Updating Code

1. Implement and commit your changes on the `main` branch.
2. Merge the changes to the `hf-deploy` branch:
   ```bash
   git checkout hf-deploy
   git merge main --no-commit
   # Keep the hf-deploy version of README.md!
   git checkout HEAD -- README.md
   git commit -m "Merge main branch code changes"
   ```
3. Push to both remotes:
   ```bash
   git push origin main
   git push hf hf-deploy:main
   ```
