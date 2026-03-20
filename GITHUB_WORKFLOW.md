# GitHub Workflow - Team Collaboration Guide

## Team Setup (Do This First!)

### 1. Create GitHub Repository
```bash
# One person (lead) creates repo
# Add 3 team members as collaborators

# Settings → Collaborators → Add people
```

### 2. Each Team Member: Clone Locally
```bash
# Clone the repo
git clone https://github.com/team/ml-25m.git
cd ml-25m

# Set your identity
git config user.name "Your Name"
git config user.email "your.email@example.com"

# Verify
git config user.name
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt

# Test import
python -c "from core.data_loader import DataLoader; print('OK')"
```

---

## Branching Strategy

### Main Branch
- `main` - Production ready, tested code only
- Protected: require pull request review before merge
- All 4 tasks integrated and working

### Personal Branches
Each member creates feature branches:
- `clf/feature-name` - Classification features
- `reg/feature-name` - Regression features
- `clust/feature-name` - Clustering features
- `reco/feature-name` - Recommendation features

### Examples
```
clf/features
clf/models
clf/training
clf/evaluation
clf/tests

reg/features
reg/models
...

clust/features
clust/clustering
...

reco/matrix
reco/knn-model
...
```

---

## Daily Workflow

### 1. Start Your Day
```bash
# Make sure you're on main
git checkout main

# Get latest changes from team
git pull origin main

# Create/switch to your feature branch
git checkout -b clf/your-feature-name
```

### 2. Make Changes
```bash
# Edit files in your task folder
nano clf/features.py
python clf/train.py

# Check what changed
git status

# See differences
git diff clf/features.py
```

### 3. Commit Your Work
```bash
# Stage changes
git add clf/

# Commit with clear message
git commit -m "clf: implement feature building for user genres

- Add basic statistics (avg_rating, num_movies)
- Add genre preference features
- Clean rare genres (< 50 users)
- Return 46-dimensional feature matrix

Closes #15"
```

### 4. Push to GitHub
```bash
# Push your branch
git push origin clf/your-feature-name

# First time? Git will tell you:
# git push --set-upstream origin clf/your-feature-name
```

### 5. Create Pull Request
Go to GitHub → Pull Requests → New PR

**Fill in the template:**
```markdown
## Description
Brief explanation of what changed

## Motivation
Why this change was needed

## Type of Change
- [x] New feature
- [ ] Bug fix
- [ ] Refactoring
- [ ] Documentation

## Changes Made
- Implemented feature building
- Added 3 models (KNN, SVM, XGBoost)
- Created training script

## Testing Done
- [x] Local testing completed
- [x] Features generate correct shape
- [x] Models train without errors
- [ ] Need integration testing

## Related Issues
Closes #15

## Screenshots / Results
Accuracy:
- KNN: 74.5%
- SVM: 91.2%
- XGBoost: 91.6%

## Checklist
- [x] Code follows style guide (PEP 8)
- [x] All functions have docstrings
- [x] Tests written and passing
- [x] Documentation updated
```

### 6. Code Review Process
**Author (you)**:
- Keep PR focused (one feature per PR)
- Respond to feedback promptly
- Make requested changes
- Re-request review when done

**Reviewers** (team members):
- Review within 24 hours if possible
- Run code locally to test
- Provide constructive feedback
- Approve when satisfied

### 7. Merge PR
Once approved:
1. GitHub shows "Merge pull request" button
2. Click it to merge into `main`
3. Delete feature branch (GitHub offers button)
4. Pull latest `main` locally:
   ```bash
   git checkout main
   git pull origin main
   ```

---

## Commit Message Format

### Good Commit Messages

```
clf: implement feature engineering for genre classification

- Extract user basic stats (avg_rating, num_movies)
- Build genre preference features (avg_genre, prop_genre)
- Filter rare genres with < 50 users
- Return DataFrame with 46 features

Related: #15
```

### Bad Commit Messages
❌ "Fixed stuff"
❌ "Updates"
❌ "work in progress"
❌ "final version"

### Template
```
[task]: one-line summary (max 50 chars)

- Bullet point 1
- Bullet point 2
- Bullet point 3

Related: #issue-number
```

---

## Handling Conflicts

### If Someone Else Changed `main`
```bash
# Pull latest main
git pull origin main

# If conflicts occur, fix in editor:
# <<<<<<<< HEAD
# your code
# ========
# their code
# >>>>>>> branch-name

# After fixing:
git add clf/
git commit -m "Resolve merge conflicts in main"
git push origin clf/your-feature
```

---

## Common Scenarios

### Scenario 1: Start Working on Classification
```bash
git checkout -b clf/build-features

# Build features.py
nano clf/features.py

git add clf/features.py
git commit -m "clf: add user feature engineering"
git push origin clf/build-features

# Create PR on GitHub
```

### Scenario 2: Another Member Merged Code
```bash
git checkout main
git pull origin main  # Get their changes

# Run integration test
python scripts/train_all.py

# If OK, start new feature
git checkout -b clf/add-models
```

### Scenario 3: You Made Mistake, Undo Commit
```bash
# Undo last commit, keep changes
git reset --soft HEAD~1
git add clf/
git commit -m "clf: fix feature building (corrected version)"
git push origin clf/your-feature --force
```

### Scenario 4: Delete Old Branch
```bash
# Delete locally
git branch -d clf/old-feature

# Delete on GitHub
git push origin --delete clf/old-feature
```

---

## Issues & Discussion

### Create an Issue
For bugs, questions, or planning:

**GitHub Issues → New Issue**

Example issue:
```markdown
## Question: How to handle missing values?

In feature engineering, some users have missing values in genre stats.

Should we:
1. Drop rows with missing values
2. Fill with mean
3. Fill with 0

@member1 @member2 thoughts?
```

### Assign Issues
- Assign to responsible member
- Link to PR: "Closes #123"
- Use labels: `bug`, `feature`, `question`, `help-wanted`

---

## Review Checklist for Reviewers

When reviewing code:

- [ ] Code is readable and follows PEP 8
- [ ] Functions have docstrings
- [ ] No hardcoded paths
- [ ] Tests added/updated
- [ ] No print() debugging left
- [ ] Handles edge cases (empty data, etc.)
- [ ] Uses shared utilities from `core/`
- [ ] Saves models correctly
- [ ] Imports from other modules correct
- [ ] README/docs updated

---

## Integration Testing

### When All 4 Tasks Are Done
```bash
# Pull latest
git checkout main
git pull origin main

# Run complete pipeline
python scripts/train_all.py

# Check outputs
ls models/clf/
ls models/reg/
ls models/clust/
ls models/reco/

# Run tests
pytest

# Check app
streamlit run app/app.py
```

---

## Troubleshooting

### "Permission denied" on Push
```bash
# Problem: SSH key not set up
# Solution: Use HTTPS or set up SSH
git remote set-url origin https://github.com/team/ml-25m.git
```

### "Merge conflict" Can't Resolve
```bash
# Abort merge
git merge --abort

# Try again from main
git checkout main
git pull origin main
git checkout -b clf/new-attempt
```

### "Lost commits" After Force Push
```bash
# See all commits
git reflog

# Recover commit XYZ
git reset --hard XYZ
```

### "Need to Update Local main"
```bash
git checkout main
git fetch origin
git reset --hard origin/main
```

---

## Weekly Sync Checklist

Every team meeting:
- [ ] All PRs reviewed and merged
- [ ] No conflicts in `main`
- [ ] Each member pushes latest work
- [ ] Integration tests pass
- [ ] Document blockers
- [ ] Plan next week's tasks

---

## GitHub Shortcuts

| Action | Command |
|--------|---------|
| List all branches | `git branch -a` |
| Switch branch | `git checkout branch-name` |
| Create + switch | `git checkout -b new-branch` |
| Delete branch | `git branch -d name` |
| See status | `git status` |
| See changes | `git diff` |
| See log | `git log --oneline -10` |
| Undo changes | `git checkout -- filename` |
| Undo commit | `git reset --soft HEAD~1` |
| See remotes | `git remote -v` |
| Update from main | `git pull origin main` |

---

## Best Practices

✅ DO:
- Create small, focused PRs (one feature per PR)
- Write clear commit messages
- Pull `main` before starting new work
- Run local tests before pushing
- Use docstrings
- Comment complex logic
- Ask for code review

❌ DON'T:
- Force push to `main`
- Commit large binary files
- Merge your own PRs without review
- Leave WIP code in commits
- Hardcode paths
- Ignore merge conflicts
- Skip tests

---

**Ready to collaborate! 🚀**

Questions? Ask on GitHub Issues!
