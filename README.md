# CONTAGIX — Day 59 / 60

[![Watch the demo](media/poster.jpg)](media/demo.mp4)

▶ **[Watch the demo video](media/demo.mp4)**
![Screenshot 1](media/screenshot-1.png)
![Screenshot 2](media/screenshot-2.png)
![Screenshot 3](media/screenshot-3.png)
![Screenshot 4](media/screenshot-4.png)
![Screenshot 5](media/screenshot-5.png)
![Screenshot 6](media/screenshot-6.png)

Systemic Risk & Financial Network Contagion Intelligence

## Run on Windows
1. Extract the complete CONTAGIX folder (do not run inside the ZIP).
2. Double-click START_CONTAGIX.bat. It checks Python dependencies and installs missing packages.
3. The application opens a browser at http://127.0.0.1:8059/ automatically once the server starts.
4. Leave the terminal running. Close with Ctrl+C.

Manual PowerShell (from the extracted CONTAGIX folder):
```powershell
py -3 -m pip install -r requirements.txt
py -3 app.py
```
If 8059 is already occupied, run `py -3 app.py --port 8159`. The launcher refuses to open the wrong project when a socket is already bound. No API keys are required. Python 3.10–3.12 recommended; local loopback only.

## Workspaces
- System observatory: live stress metrics, directed network and sector-level outcome decomposition.
- Network map: click a node or choose an institution from the inspector; filter exposures and inspect the sector matrix.
- Counterparty book: opening balance sheet, nominal and realised claims and concentration.
- Clearing engine: scenario driver shifts, entity-specific direct loss, bankruptcy cost and iteration convergence.
- Fire-sale monitor: original shocked and clearing price, sales and sector effects.
- Stress atlas: original 44-scenario reference results; click a scenario to load its live default parameters.
- Stochastic lab: independent six-factor Monte Carlo; choose paths (1,000–30,000) and seed; inspect loss quantiles and conditional default probabilities. It does NOT inherit deterministic shock or support settings.
- Intervention lab: 250 SCU bn combined support constraint; four allocation rules, live before/after and 52-candidate grid; original S42 reference diversification and bankruptcy extensions.
- Assurance: original validation counts and application numerical replay. Export CSV exports each workspace's primary data table.

## Financial engine and limitations
Original collaborator files are preserved under finance/. Monetary amounts are in fictional SCU billions. All 80 institutions are synthetic. The original solver computes coupled pro-rata clearing and endogenous fire-sale prices, with optional bankruptcy cost. The system defines a systemic crisis as at least eight defaults. Economic loss excludes internal credit loss to avoid double counting; gross internal payment shortfalls are still reported. Network layout is a sector-clustered visualisation, not geographic. The model uses stylised assumptions, not regulatory limits or investment advice. The inference and intervention grid are educational, not policy prescriptions.

The original workbook contains 50 sheets. The collaborator supplied 18,112 reference validation cases. Application replay independently compares 77,548 numerical values against supplied CSVs (zero failures within tolerance), including opening balances, liability matrices, all scenario summaries and detailed results, clearing rounds and the intervention grid. The full 30,000-path run with seed 59059 reproduced all 11 summary fields. These checks verify numerical agreement, not independent economic validity.

## Tests
```powershell
py -3 verify.py
# In a second terminal, while the server is running:
py -3 smoke_test.py
```
For another port: `py -3 smoke_test.py 8159`.
API smoke tests passed, nine view templates rendered in a JavaScript harness, syntax check passed. A full visual browser test was not possible in the build environment.

## Main files
app.py HTTP service; engine.py financial adapter; web/ HTML, CSS, JavaScript; finance/ untouched original deliverables; application_validation.csv numerical replay; verify.py & smoke_test.py test utilities.
