from fpdf import FPDF

class ReportPDF(FPDF):
    def header(self):
        if self.page_no() == 1:
            return
        self.set_font("Helvetica", "I", 8)
        self.cell(0, 5, "Part B Report: Fast Global Alignment Kernels | Abhay Pratap Rana (230055)", align="C")
        self.ln(8)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.cell(0, 10, f"Page {self.page_no()}/{{nb}}", align="C")

    def section_title(self, title):
        self.set_font("Helvetica", "B", 12)
        self.ln(3)
        self.cell(0, 7, title, new_x="LMARGIN", new_y="NEXT")
        self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
        self.ln(3)

    def subsection_title(self, title):
        self.set_font("Helvetica", "B", 10.5)
        self.ln(2)
        self.cell(0, 6, title, new_x="LMARGIN", new_y="NEXT")
        self.ln(1)

    def body_text(self, text):
        self.set_font("Times", "", 10.5)
        self.multi_cell(0, 5, text)
        self.ln(1)

    def bold_text(self, text):
        self.set_font("Times", "B", 10.5)
        self.multi_cell(0, 5, text)

    def add_table(self, headers, rows):
        self.set_font("Helvetica", "B", 10)
        col_w = (self.w - self.l_margin - self.r_margin) / len(headers)
        for h in headers:
            self.cell(col_w, 7, h, border=1, align="C")
        self.ln()
        self.set_font("Times", "", 10)
        for row in rows:
            for val in row:
                self.cell(col_w, 7, val, border=1, align="C")
            self.ln()
        self.ln(2)


pdf = ReportPDF()
pdf.alias_nb_pages()
pdf.set_auto_page_break(auto=True, margin=25)
pdf.add_page()
pdf.set_margins(25.4, 25.4, 25.4)  # 1 inch = 25.4 mm
pdf.set_y(25.4)

# Title
pdf.set_font("Helvetica", "B", 15)
pdf.cell(0, 8, "Part B Report: Fast Global Alignment Kernels", align="C", new_x="LMARGIN", new_y="NEXT")
pdf.set_font("Helvetica", "", 10)
pdf.cell(0, 6, "Advanced Machine Learning - Mid-Semester Examination", align="C", new_x="LMARGIN", new_y="NEXT")
pdf.set_font("Helvetica", "I", 10)
pdf.cell(0, 6, "Abhay Pratap Rana | Roll No: 230055 | March 2025", align="C", new_x="LMARGIN", new_y="NEXT")
pdf.ln(4)

# 1. Paper Summary
pdf.section_title("1. Paper Summary")
pdf.body_text(
    "Cuturi (2011) addresses the problem of comparing variable-length time series using kernel methods. "
    "The standard approach, Dynamic Time Warping (DTW), finds the single best alignment between two sequences "
    "and returns a distance score. However, DTW distance is not positive definite, which means it cannot be "
    "directly used as a kernel for methods like SVMs without losing theoretical convergence guarantees. "
    "The paper proposes the Global Alignment Kernel (GAK), which instead of picking just the optimal alignment, "
    "sums the exponentiated similarity scores over all possible monotonic alignments between two sequences. "
    "The key insight is that this summation -- computed efficiently in O(nm) time via dynamic programming -- "
    "produces a positive definite kernel whenever the underlying local similarity function (e.g., a Gaussian kernel) "
    "is itself positive definite. This allows GAK to be plugged into any kernel method with full theoretical backing, "
    "something that was not possible with DTW-based kernels. The paper also introduces a faster variant, the "
    "Triangular Global Alignment (TGA) kernel, which restricts alignments to a band around the diagonal, and "
    "demonstrates competitive classification accuracy on UCR benchmark datasets."
)

# 2. Reproduction Setup and Results
pdf.section_title("2. Reproduction Setup and Results")

pdf.subsection_title("2.1 Setup")
pdf.body_text(
    "I reproduced a simplified version of the GAK algorithm on a synthetic dataset. The dataset consists of "
    "200 variable-length time series (100 sine-based, 100 cosine-based) with lengths uniformly sampled between "
    "40 and 60 time steps. Each signal has random perturbations in frequency, phase, and amplitude, with additive "
    "Gaussian noise (std = 0.5). All series are z-normalized before kernel computation. The GAK is computed using "
    "the DP recursion from Equation (1) of the paper with a Gaussian local kernel (sigma = 1.0), followed by "
    "normalization. An SVM with C = 1.0 is trained on the precomputed kernel matrix with a 70/30 train-test split."
)

pdf.subsection_title("2.2 Results")
pdf.add_table(
    ["Method", "Accuracy"],
    [
        ["GAK-SVM (ours)", "0.950"],
        ["DTW-SVM (baseline)", "0.933"],
        ["Euclidean-SVM", "0.967"],
    ]
)

pdf.subsection_title("2.3 Honest Commentary on Gaps")
pdf.body_text(
    "There are important differences between my reproduction and the original paper. First, the paper evaluates "
    "on real UCR benchmark datasets with diverse time series types, while I use a simple synthetic dataset -- the "
    "patterns are much easier to separate than real ECG or motion data. Second, the paper reports error rates across "
    "multiple UCR datasets and compares against 1-NN DTW, whereas I only test on one synthetic task. Third, the "
    "Euclidean baseline slightly outperforms GAK here, likely because with moderate noise and relatively similar "
    "lengths (40-60), raw feature comparison still works well -- the alignment advantage of GAK becomes more "
    "pronounced with larger length variations or more complex temporal patterns. Fourth, I did not implement the "
    "Triangular Global Alignment (TGA) kernel, which the paper uses for computational speedup. Despite these gaps, "
    "the core finding holds: GAK produces a valid positive definite kernel that works with SVM and outperforms "
    "the DTW-based kernel, which is the paper's main claim."
)

# 3. Ablation Findings
pdf.section_title("3. Ablation Findings")

pdf.subsection_title("Ablation 1: Replacing Gaussian Local Kernel with Linear Similarity")
pdf.body_text(
    "The Gaussian local kernel was replaced with a linear clipped function: max(0, 1 - ||xi - yj||^2 / 2*sigma^2). "
    "This drops accuracy from 95.0% to 78.3%, a significant degradation of 16.7 percentage points. "
    "This ablation reveals that the exponential form of the local kernel is structurally important. The Gaussian "
    "kernel is positive definite, which Proposition 1 of the paper requires for the overall GAK to be PD. The "
    "linear clipped function is not PD, so the resulting kernel matrix can have negative eigenvalues, leading to "
    "an ill-posed SVM optimization. Additionally, the hard cutoff at zero means any pair of points with squared "
    "distance exceeding 2*sigma^2 contributes nothing, losing the smooth tail information that the Gaussian provides."
)

pdf.subsection_title("Ablation 2: Replacing Sum-Over-Alignments with Max (Best Alignment Only)")
pdf.body_text(
    "The DP recursion's sum was changed to use max instead, keeping only the best partial alignment at each step. "
    "This drops accuracy from 95.0% to 90.0%. This ablation directly tests the paper's core contribution. "
    "Using max reduces GAK to something resembling DTW in the kernel domain -- only the single best alignment path "
    "matters. The 5-point accuracy drop confirms that aggregating over all alignments provides richer similarity "
    "information. Near-optimal alignments carry useful discriminative signal that the max operation discards. "
    "Moreover, the max operation does not preserve positive definiteness, so this variant loses the theoretical "
    "guarantees that make GAK attractive for kernel methods."
)

pdf.add_table(
    ["Variant", "Accuracy", "Change"],
    [
        ["Full GAK", "0.950", "--"],
        ["Ablation 1 (Linear kernel)", "0.783", "-16.7%"],
        ["Ablation 2 (Max only)", "0.900", "-5.0%"],
    ]
)

# 4. Failure Mode
pdf.section_title("4. Failure Mode")
pdf.body_text(
    "I constructed a scenario where GAK fails by generating time series with heavy noise (std = 1.5, exceeding "
    "the signal amplitude) and extreme length variation (15 to 150 time steps, a 10:1 ratio). On this dataset, "
    "GAK-SVM achieves 47.9% accuracy -- worse than random chance (50%) for a balanced binary task."
)
pdf.body_text(
    "Three factors explain this failure. First, when noise dominates the signal, the local kernel values become "
    "essentially random -- a true corresponding pair is not measurably more similar than a random pair, so the "
    "alignment has no reliable signal to work with. Second, aligning a 15-step series to a 150-step series forces "
    "each element of the short series to match roughly 10 elements of the long one. These forced many-to-one "
    "mappings are meaningless and inject artificial similarity. Third, the number of valid alignments grows "
    "combinatorially with the length difference, so the kernel value ends up reflecting sequence lengths more than "
    "sequence content."
)
pdf.body_text(
    "As a potential fix, I applied a moving-average smoothing filter (window size 5) before computing GAK. This "
    "improved accuracy modestly from 47.9% to 52.1%. The improvement is small because smoothing helps with noise "
    "but cannot address the fundamental length-mismatch problem. A more effective fix would combine smoothing with "
    "length-aware normalization or use the paper's triangular constraint (parameter T) to limit the alignment band."
)

# 5. Reflection
pdf.section_title("5. Reflection")

pdf.set_font("Times", "B", 10.5)
pdf.cell(0, 5, "What I could not implement.", new_x="LMARGIN", new_y="NEXT")
pdf.set_font("Times", "", 10.5)
pdf.multi_cell(0, 5,
    "I did not implement the Triangular Global Alignment (TGA) kernel from Section 4 of the paper, which restricts "
    "alignments to a band of width T around the diagonal. This is important for both computational efficiency "
    "(O(nT) vs. O(nm)) and can improve accuracy by removing unreasonable warping paths. I also could not test on "
    "real UCR benchmark datasets due to time constraints, which would have given a fairer comparison with the "
    "paper's reported results."
)
pdf.ln(2)

pdf.set_font("Times", "B", 10.5)
pdf.cell(0, 5, "What surprised me.", new_x="LMARGIN", new_y="NEXT")
pdf.set_font("Times", "", 10.5)
pdf.multi_cell(0, 5,
    "I was surprised that the Euclidean SVM baseline slightly outperformed GAK on my synthetic dataset. This made me "
    "realize that alignment-based methods shine when temporal misalignment is a genuine challenge in the data -- "
    "on relatively clean, similar-length signals, the overhead of alignment can actually hurt by introducing extra "
    "degrees of freedom that the noise exploits. I was also surprised by how dramatically the linear kernel ablation "
    "degraded performance (78.3%), which really drove home that positive definiteness is not just a theoretical "
    "nicety but has direct practical consequences."
)
pdf.ln(2)

pdf.set_font("Times", "B", 10.5)
pdf.cell(0, 5, "What I would revisit with more time.", new_x="LMARGIN", new_y="NEXT")
pdf.set_font("Times", "", 10.5)
pdf.multi_cell(0, 5,
    "First, I would implement the TGA kernel and study the effect of the bandwidth parameter T on both accuracy "
    "and runtime. Second, I would test on 2-3 real UCR datasets (e.g., GunPoint, ECG200) to see how GAK performs "
    "on data with genuine temporal variability. Third, I would do a proper hyperparameter search over sigma using "
    "cross-validation, as the paper suggests -- my fixed sigma = 1.0 is unlikely to be optimal. Finally, I would "
    "explore whether combining GAK with the smoothing preprocessing could yield a more robust method for noisy "
    "real-world data."
)
pdf.ln(4)

# References
pdf.section_title("References")
pdf.set_font("Times", "", 9.5)
refs = [
    "[1] M. Cuturi, \"Fast Global Alignment Kernels,\" Proceedings of the 28th International Conference on Machine Learning (ICML), pp. 929-936, 2011.",
    "[2] H. Sakoe and S. Chiba, \"Dynamic programming algorithm optimization for spoken word recognition,\" IEEE Transactions on Acoustics, Speech, and Signal Processing, 26(1):43-49, 1978.",
    "[3] B. Schoelkopf and A. Smola, Learning with Kernels, MIT Press, 2002.",
]
for ref in refs:
    pdf.multi_cell(0, 4.5, ref)
    pdf.ln(1)

pdf.output("report.pdf")
print(f"Report generated: report.pdf ({pdf.page_no()} pages)")
