# A Survey of Expectation-Maximization Methods for Policy Optimization in Deep Reinforcement Learning

Adrian Mircea Nenu, Satya Prakash Dash\*, Victor M. Yeom-Song\*, Yingxiao Huo, Beining Zhang, Yihe Zhou, Hossein Abdi, Brendan Bennett, Samuel Kaski, Mingfei Sun

\* Equal contribution

*A plain-Markdown rendering of the arXiv version of the paper, generated from its LaTeX source. Section, equation, theorem, figure and table numbers match the PDF. The figures are drawn in the PDF; here each keeps its caption and the text it contains.*

## Abstract

Policy optimization is a central problem in reinforcement learning (RL) for which many approaches have been developed to address convergence, stability, and sample efficiency. Expectation-Maximization (EM) brings a probabilistic perspective on policy optimization, viewing it as maximum-likelihood estimation in a latent-variable model, spanning continuous control and robotics, offline RL, preference-based alignment of large language models, self-training with verifiable rewards, learning in world models, diffusion and flow-matching models. In this view, optimality is introduced as observed evidence. Policy optimization is accomplished by inferring which actions are most likely conditioned on achieving future returns. We survey and unify EM-based methods for policy optimization in deep RL through a framework that we term *materialize-then-project*. In the canonical *E-step*, a non-parametric target policy is materialized by reweighting an anchor policy by exponentiated advantages. In the *M-step*, a parametric policy is projected onto that target through weighted maximum-likelihood estimation. We organize the surveyed literature according to modifications that methods make to the canonical EM loop’s *E-step* or *M-step*. In addition, we consolidate the practical implementation techniques, including temperature adaptation, advantage estimation and filtering, and trust-region constraints. Finally, we empirically examine a subset of these techniques and provide diagnostics, code-level optimizations, and reproducible implementations.

## 1 Introduction

Expectation-Maximization (EM) is a general framework for maximum-likelihood estimation in latent-variable models (Dempster et al. 1977). It alternates between inferring the latent variables under the current model parameters (the *E-step*) and updating the model parameters given the inferred latent-variable distribution (the *M-step*). Both steps improve, or leave unchanged, the evidence lower bound (ELBO), thereby ensuring that the marginal likelihood is non-decreasing. Owing to its flexibility in defining the latent variables and notions of optimality, as well as in implementing the *E-step* and *M-step* (Neal and Hinton 1998), EM admits a broad range of algorithmic instantiations.

Interest in applying EM to policy optimization in reinforcement learning (RL) has steadily grown, with EM-inspired methods having emerged across continuous-control RL (Peters and Schaal 2007; Peters et al. 2010; Abdolmaleki, Springenberg, Tassa, et al. 2018; Song et al. 2020), offline and self-training RL (Peng et al. 2019; Wang et al. 2020; Gulcehre et al. 2023), Large Language Model (LLM) alignment (Ji et al. 2024; He et al. 2025), LLM reasoning with verifiable rewards (Zelikman et al. 2022; Phan et al. 2023; Singh et al. 2024), learning in world models (Abdolmaleki et al. 2025; Hafner et al. 2025), and expressive generative policies parameterized by diffusion and flow matching (Ding et al. 2024; Ren et al. 2025; Zhang et al. 2024). The upward trend demonstrates the versatility of EM in policy optimization, as well as the need for a unifying perspective to understand the commonalities and differences across these methods.

When EM is applied to policy optimization, the action is treated as a latent variable and optimality as observed evidence. The policy is then updated by maximizing the likelihood of the actions that are most probable given optimality, which inverts the fundamental question of reinforcement learning – *Which actions maximize future reward?* – into

*Assuming future reward is maximized, which actions were most likely to have been taken?*

In canonical form, the *E-step* materializes a non-parametric target distribution over actions that improves a regularized value objective and the *M-step* projects a parametric policy onto the target distribution, a loop which we call *materialize-then-project*. The two-step alternation is coordinate ascent on the evidence lower bound of the likelihood of optimality. If the likelihood is fixed across iterations and both steps are exact, EM never decreases it (Dempster et al. 1977). Most of the methods we survey re-estimate the likelihood from the current policy, so we use *materialize-then-project* to name the structure of an algorithm, which is broader than generalized EM (Dempster et al. 1977), and state separately what every family is guaranteed (Table 15). The alterations to the canonical loop, which we categorize in this survey, are motivated by the need to solve more complex tasks and use more complex model architectures such as those of transformer-based large language models.

**Our contributions are as follows.**

- We split the **EM-based policy optimization literature into five buckets**, starting with the canonical EM loop and following up with four families which modify the *E-step*, the *M-step*, or both, and we provide a taxonomy of the surveyed methods by their modifications. Section 5 states which methods we include and where we place them, and Table 4 summarizes the five families.

- We expand our literature review to include a broader range of applications and techniques than previous surveys, in order to **bridge multiple domains and communities**, spanning robotics, natural language processing, language models, and computer vision.

- We state **which guarantees apply to which families** with results that come from generalized EM and policy mirror descent literature. When the signal is fixed across iterations, the evidence does not decrease, as in classical EM. When the signal is re-estimated from the current policy, we bound the improvement of the expected return. Most methods that replace the projection by weighted maximum-likelihood estimation (MLE) have no guarantee.

- We collect the **code-level optimizations** and implementation detail that make the EM setting practical. These cover how to control the temperature and tilt, build and stabilize the advantage signal, shape the support by filtering, keep the target tractable in large action spaces, and anchor the reference policy through a target network for the *E-step*, and how to set the projection direction and impose the trust region for the *M-step*.

- We isolate a subset of these optimizations in **sweeps and ablations** on our reference implementations, which we provide for reproducibility[^1].

**Related Work** Several surveys address related but orthogonal dimensions of the reinforcement-learning landscape. Deisenroth et al. (2013) give one of the earliest systematic accounts of the EM-based policy update, surveying policy search for robotics and classifying model-free methods by their policy evaluation, policy update, and exploration strategies, with RWR and PoWER (Section 4) forming the EM branch. EM is one branch of their taxonomy, focused on episodic robot motor skill with low-dimensional movement primitives. We make the *materialize-then-project* loop our central framing and push into the deep and generative policy classes, language-model alignment and reasoning settings that postdate their review. Closest to our framing but with a focus on control tasks, Levine (2018) reviews the control-as-inference perspective, deriving maximum-entropy RL as exact (deterministic-dynamics) or variational (stochastic-dynamics) inference in the optimality graphical model. It predates modern uses of EM (transformers, language models) and does not discuss code-level optimizations that enable practical implementation. The *E-step* with a KL penalty to the previous iterate is also one step of policy mirror descent. Geist et al. (2019), Vieillard et al. (2020), Xiao (2022) and Lan (2023) analyze this step as an optimization method. In Appendix D we leverage their improvement and convergence results. Moerland et al. (2022) unify planning and reinforcement learning as a search-and-backup process that fixes root states, runs trials, and backs up the resulting returns into value estimates to solve an MDP, illustrated on algorithms such as Q-learning (Watkins and Dayan 1992), MCTS (Coulom 2007; Kocsis and Szepesvári 2006), and AlphaZero (Silver et al. 2018). They focus on search and backup while we focus on task-agnostic policy-optimization EM. None of the methods we survey is among those they cover, REPS appearing there as a citation for entropy regularization, and their MCTS and AlphaZero enter our survey as the *E-step* search in MCTS-RPO (Section 5.1). Prudencio et al. (2024) survey offline RL, and although they derive the exponentiated-advantage weighted-MLE update, they focus strictly on the offline policy family for control tasks and do not explore language models or the more recent literature. Kaufmann et al. (2025) review RL from human feedback across control, robotics, and language models, but organize methods by the type of feedback and do not cover the offline RL or the verifiable-reward reasoning methods which we include. Wang et al. (2024) organize LLM post-training methods by policy gradients, a framing that excludes continuous control, robotics, and classical offline RL and does not recover the weighted-MLE projection. Cao et al. (2024) examine scalable automated alignment techniques, classifying them by the source of the alignment signal. Xiao et al. (2026) focus on Direct Preference Optimization and its variants, a reward-model-free slice of alignment that removes the explicit policy-optimization step we study. Table 1 positions this survey against related works.

**Table 1.** Prior surveys positioned along the axes used above. A dash in the last column marks a survey in which EM is not used in their taxonomy.

| **Survey** | **Domain coverage** | **Organizing principle** | **EM** |
|:---|:---|:---|:---|
| Deisenroth et al. (2013) | Robotics; episodic motor skills | Policy evaluation, policy update, exploration strategy | One branch of the policy-update axis |
| Levine (2018) | Control | Inference in the optimality model | Yes, for control |
| Moerland et al. (2022) | Planning and RL | Search and backup | — |
| Prudencio et al. (2024) | Offline RL; control | Offline policy families | Derived for the offline family |
| Cao et al. (2024) | LLM alignment | Source of the alignment signal | — |
| Xiao et al. (2026) | LLM alignment; DPO variants | Reward-model-free preference optimization | Step removed |
| Wang et al. (2024) | LLM post-training | Policy gradients | Not recovered |
| Kaufmann et al. (2025) | Control, robotics, LLMs | Type of human feedback | — |
| Our survey | Control, robotics, offline RL, LLM alignment, verifiable-reward reasoning, generative policies | Position relative to the *materialize-then-project* loop | Central axis |

## 2 Preliminaries

*We collect the main notations used in this work in Appendix A (Table 2).* Reinforcement learning is a general formulation for the problem of sequential decision making under uncertainty, where an agent learns to maximize cumulative rewards through interactions with an environment (Sutton and Barto 2018). We consider the discounted RL setting, where we seek to optimize a policy $\pi$ for a Markov decision process (MDP). The MDP is formulated as the tuple $(\mathcal{S}, \mathcal{A}, P, r, \gamma, \rho_0)$ of state and action spaces, transition kernel $P(s'\mid s,a)$, reward $r(s,a)$, discount $\gamma\in[0,1]$ (with $\gamma<1$ in the infinite-horizon case and $\gamma=1$ admitted under a finite or episodic horizon), and initial-state distribution $\rho_0$. A stationary policy $\pi(a\mid s)$ defines how the agent interacts with the MDP, inducing a trajectory distribution $p_\pi$ over $\tau = (s_0, a_0, s_1, \dots, a_{t-1}, s_t)$ with discounted trajectory return $R(\tau)$,
$$
p_\pi(\tau)
  \;=\;
  \rho_0(s_0)\prod_{t}\pi(a_t\mid s_t)\,P(s_{t+1}\mid s_t, a_t), \quad R(\tau) = \sum_{t\ge 0}\gamma^t r(s_t,a_t).
$$
Using the return we can define the state-value $V^\pi$, the action-value $Q^\pi$, and the advantage $A^\pi$,
$$
V^\pi(s) = \mathbb{E}_{p_\pi}[R(\tau)\mid s_0{=}s], \quad Q^\pi(s,a) = \mathbb{E}_{p_\pi}[R(\tau)\mid s_0{=}s, a_0{=}a], \quad A^\pi(s,a) = Q^\pi(s,a)-V^\pi(s).
$$
The advantage can be estimated without a learned $V^\pi$ by centering the sampled returns on the average return of the actions for a given state.

The **policy optimization** objective is $J(\pi) = \mathbb{E}_{\tau\sim p_\pi}[R(\tau)]$, the expected return under the policy’s own trajectory distribution. Because $p_\pi$ depends on the policy, the gradient cannot be moved inside the expectation over $p_\pi$. The **policy-gradient** theorem (Sutton et al. 2000; Williams 1992) follows from the log-derivative identity, expressing the gradient of $J(\pi_\theta)$ for a parametric policy $\pi_\theta(a\mid s)$ as a score-function expectation under the current policy and its discounted state-visitation distribution. For the infinite-horizon discounted setting, this formulation requires $0 \leq \gamma < 1$, with
$$
d^{\pi_\theta}(s)
  =
  (1-\gamma)\sum_{t\geq 0}
  \gamma^t \Pr_{p_{\pi_\theta}}(s_t=s).
$$
Using the advantage function in place of the action-value function gives
$$
\nabla_\theta J(\pi_\theta)
  =
  \frac{1}{1-\gamma}
  \mathbb{E}_{\substack{
    s\sim d^{\pi_\theta},\\
    a\sim\pi_\theta(\cdot\mid s)
  }}
  \left[
    \nabla_\theta\log\pi_\theta(a\mid s)
    A^{\pi_\theta}(s,a)
  \right],
$$
where $A^{\pi_\theta}(s,a)$ is the advantage function. Subtracting the state-value baseline preserves the expected gradient while typically reducing variance. This expression scales the score $\nabla_\theta\log\pi_\theta$ by the advantage at every policy update. For a finite-horizon undiscounted objective with $\gamma=1$, the corresponding trajectory-based form is
$$
\nabla_\theta J(\pi_\theta)
  =
  \mathbb{E}_{\tau\sim p_{\pi_\theta}}
  \left[
    \sum_{t=0}^{T-1}
    \nabla_\theta\log\pi_\theta(a_t\mid s_t)
    A_t^{\pi_\theta}(s_t,a_t)
  \right],
$$
where $T$ is the finite horizon and $A_t^{\pi_\theta}$ denotes the time-dependent advantage function.

Conservative policy iteration (CPI) (Kakade and Langford 2002) establishes a framework for conservative policy updates with monotonic-improvement guarantees. Trust region policy optimization (TRPO) (Schulman et al. 2015) develops this principle by optimizing a surrogate objective subject to a KL-divergence constraint, using an approximate natural-policy-gradient step (Kakade 2001). Proximal policy optimization (PPO) (Schulman et al. 2017) provides a simpler alternative that uses a clipped surrogate objective to discourage excessively large changes in action probabilities. PPO reuses samples collected under an older policy $\pi_{\mathrm{old}}$ over several epochs, and since the policy-gradient theorem is on-policy, it corrects the action probabilities using the importance ratio
$$
w_\theta(a\mid s)
  =
  \frac{\pi_\theta(a\mid s)}
       {\pi_{\mathrm{old}}(a\mid s)}.
$$
This ratio corrects the action distribution conditional on the sampled state, but the states remain distributed according to $d^{\pi_{\mathrm{old}}}$, not $d^{\pi_\theta}$. PPO’s clipped surrogate objective is
$$
\mathcal{L}_{\mathrm{PPO}}(\theta)
  =
  \mathbb{E}_{\substack{
    s\sim d^{\pi_{\mathrm{old}}},\\
    a\sim\pi_{\mathrm{old}}(\cdot\mid s)
  }}
  \left[
    \min\left(
      w_\theta(a\mid s) A^{\pi_{\mathrm{old}}}(s,a),
      \operatorname{clip}\left(
        w_\theta(a\mid s),
        1-\varepsilon_{\mathrm{clip}},
        1+\varepsilon_{\mathrm{clip}}
      \right) A^{\pi_{\mathrm{old}}}(s,a)
    \right)
  \right],
$$
where $\varepsilon_{\mathrm{clip}}>0$ controls the clipping interval. Unlike TRPO’s explicit KL-divergence constraint, this clipping mechanism does not impose a hard bound on the policy update.

**Autoregressive language** generation can be formulated as a contextual MDP with deterministic state transitions. A prompt $x$ from a data distribution $\mathcal{D}$ initializes the state, actions are tokens $y_t$ from a vocabulary $\mathcal{V}$, the state at step $t$ is the prefix $(x, y_{<t})$, transitions append $y_t$ to the prefix, the full completion is $y = (y_1, \ldots, y_T)$, and reward is either dense at the token level or sparse $r(x,y)$ at the terminal step $T$ (outcome reward). The policy factorizes as $\pi_\theta(y\mid x) = \prod_{t=1}^T \pi_\theta(y_t\mid x, y_{<t})$, and because generation terminates at step $T$, the episode is finite-horizon. With $\gamma=1$ the undiscounted trajectory return is the sum of per-step rewards, which for outcome reward (at terminal step $T$) is the sequence-level sparse reward $r(x,y)$. The reward reduces to a binary correctness signal when using a verifier that checks the final answer, as in the rule-based accuracy rewards of DeepSeek-R1 (Guo et al. 2025).

In **RL from Human Feedback (RLHF)** for LLM alignment (Christiano et al. 2017; Ziegler et al. 2019; Stiennon et al. 2020; Ouyang et al. 2022), the reward is typically a learned preference model $r_\phi$ with parameters $\phi$ and a KL penalty ties the updated policy to a pretrained reference $\pi_{\mathrm{ref}}$
$$
\begin{equation*}
  \max_{\pi_\theta}\;
  J_{\mathrm{RLHF}}(\pi_\theta; \pi_{\mathrm{ref}})
  \;\coloneqq\;
  \max_{\pi_\theta}\;
  \underbrace{\mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi_\theta(y\mid x)}\!\left[r_\phi(x,y)\right]}_{\text{maximize reward}}
  \;-\;
  \alpha\,
  \underbrace{\mathbb{E}_{x \sim \mathcal{D}}\!\left[
      D_{\mathrm{KL}}\!\bigl(\pi_\theta(y\mid x)\,\|\,\pi_{\mathrm{ref}}(y\mid x)\bigr)
  \right]}_{\text{stay close to }\pi_{\mathrm{ref}}},
\end{equation*}
$$
with $\alpha > 0$ the strength of the penalty. The objective is maximized by the reward-tilted reference policy $\pi^\star(y\mid x)\propto\pi_{\mathrm{ref}}(y\mid x)\exp(r_\phi(x,y)/\alpha)$ (Peters et al. 2010). When no scalar reward is available, the signal can be learned from **preference pairs**. A preference dataset $\mathcal{D}_{\mathrm{pref}} = \{(x_i, y_i^+, y_i^-)\}$ pairs, per prompt $x_i$, a preferred response $y_i^+$ with a dis-preferred one $y_i^-$, labeled by a human or a stronger model. The Bradley–Terry model (Bradley and Terry 1952) posits that the probability a response is preferred is logistic in a latent reward difference,
$$
p(y^+ \succ y^- \mid x)
  \;=\;
  \sigma\!\big(r_\phi(x, y^+) - r_\phi(x, y^-)\big),
  \qquad
  \sigma(u) = \tfrac{1}{1+e^{-u}},
$$
and the reward model $r_\phi$ is estimated by minimizing the negative log-likelihood of the observed comparisons,
$$
\mathcal{L}(\phi)
  \;=\;
  -\,\mathbb{E}_{(x, y^+, y^-)\sim\mathcal{D}_{\mathrm{pref}}}
  \!\big[\log\sigma\!\big(r_\phi(x, y^+) - r_\phi(x, y^-)\big)\big],
$$
the cross-entropy of the preference labels. Inverting the reward-tilted optimum $\pi^\star$ above reads the reward as the policy log-ratio $r(x,y) = \alpha\log\big(\pi_\theta(y\mid x)/\pi_{\mathrm{ref}}(y\mid x)\big)$ up to a prompt-dependent constant, and substituting this into the Bradley–Terry likelihood turns reward modeling and RL into a single supervised loss on the policy log-ratios (Rafailov et al. 2023).

## 3 Basics: Policy Optimization as EM

Given observation $x$ and latent variable $z$ with joint $p_\theta(x,z)=p(x\mid z)\,p_\theta(z)$, the marginal log-likelihood $\log p_\theta(x)=\log\sum_z p_\theta(x,z)$ is generally intractable. EM sidesteps this by introducing an auxiliary distribution $q(z)$ over the latent and turning the marginal log-likelihood into a tractable **evidence lower bound** (ELBO)

$$
\log p_\theta(x)
  \;=\;
  \underbrace{\mathbb{E}_{q(z)}[\log p_\theta(x,z)] + \mathcal{H}(q)}
  _{\mathcal{J}\;=\;\mathrm{ELBO}(q,\theta)}
  \;+\;
  D_{\mathrm{KL}}\!\big(q(z)\,\big\|\,p_\theta(z\mid x)\big). \tag{1}
$$

Here $\mathcal{H}(q)$ is the entropy of $q$, and $D_{\mathrm{KL}}$ is the KL divergence from $q$ to the true posterior $p_\theta(z\mid x)$. Because that KL term is non-negative, the ELBO is a lower bound on $\log p_\theta(x)$, tight when $q$ equals the posterior. EM alternates two ascents on $\mathrm{ELBO}(q,\theta)$. The *E-step* maximizes over $q$ with $\theta_k$ held fixed. Because $\log p_{\theta_k}(x)$ is independent of $q$, this is equivalent to minimizing the KL term in Equation (1), which vanishes at the posterior $q_{k+1}(z)=p_{\theta_k}(z\mid x)$ and makes the bound tight, $\mathrm{ELBO}(q_{k+1},\theta_k)=\log p_{\theta_k}(x)$. The *M-step* then maximizes over $\theta$ with $q_{k+1}$ held fixed, $\theta_{k+1}=\arg\max_\theta \mathbb{E}_{q_{k+1}}[\log p_\theta(x,z)]$. Since both steps raise (or preserve) the ELBO, the marginal likelihood is non-decreasing,

$$
\log p_{\theta_{k+1}}(x)\;\ge\;\log p_{\theta_k}(x). \tag{2}
$$

Generalized EM (Dempster et al. 1977) loosens the *M-step*, which no longer needs to maximize, since an ascent step on $\mathbb{E}_q[\log p_\theta(x,z)]$ that increases it already preserves monotonicity Equation (2).

Policy optimization as EM dates back to Dayan and Hinton (1997), with a variational inference perspective on RL that views reward maximization as maximum likelihood in a latent-variable model and solves it by EM. For a deep-dive into variational inference we recommend the work of Blei et al. (2017). In the policy setting the latent $z$ is an action $a$, the model is the parametric policy $\pi_\theta(a\mid s)$, and the observed evidence $x$ is optimality, with the state $s$ entering as conditioning context, as illustrated by Figure 1. Taking optimality to have the one-step likelihood $p(\mathcal{O}{=}1\mid s,a)\propto\exp(Q^{\pi_k}(s,a)/\alpha)$, the *E-step*’s posterior $p_{\theta_k}(z\mid x)$ is the solution of a regularized advantage-maximization at the current policy $\pi_k$,

$$
q_{k+1}
  \;=\;
  \arg\max_q
  \Big(
    \underbrace{\mathbb{E}_{a\sim q}\!\big[A^{\pi_k}(s,a)\big]}_{\text{maximize advantage}}
    \;-\;
    \alpha\,\underbrace{D_{\mathrm{KL}}\!\big(q(\cdot\mid s)\,\|\,\pi_k(\cdot\mid s)\big)}_{\text{stay close to }\pi_k}
  \Big), \tag{3}
$$

which is solved in closed form by a reward-tilted reweighting of $\pi_k$ with temperature $\alpha$,

$$
q_{k+1}(a\mid s)
  \;=\;
  \frac{1}{Z(s)}\,
  \underbrace{\pi_k(a\mid s)}_{\text{anchor}}\,
  \underbrace{\exp\!\Big(A^{\pi_k}(s,a)/\alpha\Big)}_{\text{advantage tilt}}. \tag{4}
$$

Here $Z(s)$ is the per-state normalizer that makes $q_{k+1}(\cdot\mid s)$ a proper distribution. Mostly, we keep the $\propto$ shorthand and restore $Z(s)$ where a method uses it explicitly.

The likelihood $\exp(Q^{\pi_k}(s,a)/\alpha)$ is a one-step relaxation, in which the action at $s$ is latent, $\pi_k$ acts afterwards, and the future enters through the expected return $Q^{\pi_k}$. In the trajectory-level model of Equation (14), where every action is latent, the exact posterior scores actions by soft-optimal future values instead, and exact inference there is also optimistic under stochastic dynamics (Rawlik et al. 2012; Levine 2018). Constraining $q$ to the true dynamics removes the optimism but not the soft values. Equation (4) is therefore the exact posterior under the one-step relaxation but not in the trajectory-level model. Since $V^{\pi_k}(s)$ does not depend on $a$, the factor $\exp(V^{\pi_k}(s)/\alpha)$ cancels on normalization, so tilting $\pi_k$ by $Q^{\pi_k}$ or by $A^{\pi_k}$ gives the same target.

The methods we surveyed specialize this approach and vary in what the exponent scores, which anchor is tilted, or the limit in which the tilt is taken.

In the *M-step* the expected log-likelihood $\mathbb{E}_{q_{k+1}}[\log p_\theta(x,z)]$ reduces to $\mathbb{E}_{q_{k+1}}[\log\pi_\theta(a\mid s)]$, so the *M-step* projects the target $q_{k+1}$ onto the parametric family, often with a trust-region term on $D_{\mathrm{KL}}(\pi_k\|\pi_\theta)$. This forward projection is the weighted maximum-likelihood update

$$
\theta_{k+1}
  \;=\;
  \arg\max_\theta\;
  \underbrace{\mathbb{E}_{a\sim q_{k+1}}\!\big[\log\pi_\theta(a\mid s)\big]}_{\text{projection}}. \tag{5}
$$

Drawn as samples from $\pi_k$, this is the weighted regression $\max_\theta\mathbb{E}_{a\sim\pi_k}\!\big[\exp(A^{\pi_k}(s,a)/\alpha)\,\log\pi_\theta(a\mid s)\big]$, in which the weight is formed at $\pi_k$ and detached from $\theta$. Throughout, $\pi_k$ denotes the loop’s current anchor policy and $\pi_\theta$ the *M-step*’s optimization variable. When the anchor is the parametric iterate we identify $\pi_k=\pi_{\theta_k}$, while offline methods anchor instead on a behavior policy $\mu$ and alignment methods on a frozen reference $\pi_{\mathrm{ref}}$. Because the one-step likelihood $\exp(Q^{\pi_k}/\alpha)$ is rebuilt from the current policy at every iteration, Equation (2) holds within an iteration but does not chain across iterations. Appendix D states what does hold, and this depends on whether the signal $S$ in the exponent changes between iterations. When $S$ is fixed, as with a frozen verifier or reward model, every iteration ascends the same free energy. The loop is then generalized EM, and the evidence $\log\mathbb{E}_{\pi_\theta}[\exp(S/\alpha)]$ does not decrease (Theorem D.2). This also needs a projection that ascends $\mathbb{E}_q[\log\pi_\theta]$, which a loss such as the reverse KL of soft actor-critic need not do. For a binary verifier this evidence is the log-probability of acceptance. For a graded signal it is a soft maximum of $S$, not the expected return. When $S$ is an advantage re-estimated at $\pi_k$, for example by a critic refit to every new policy, the objective changes at every iteration, and Proposition D.18 bounds the return one step at a time instead. Every step raises the return by at least the advantage that the *E-step* target gains over $\pi_k$, minus the advantage-estimation error and the gap between the fitted policy and its target. This gain is nonnegative whenever the target reweights $\pi_k$ by a nondecreasing function of the advantage, from the exponential tilt to best-of-$K$ selection and accept-if-correct gates.

> **Example 1** (Materialize-then-project in a two-action bandit). Take two actions with a fixed signal $A=(A_1,A_2)=(+1,-1)$ and temperature $\alpha=1$, so a single logit $\theta$ parameterizes the policy, $\pi_\theta=(\sigma(\theta),\,1-\sigma(\theta))$. The likelihood of optimality is $\log p_\pi(\mathcal{O}{=}1)=\log\mathbb{E}_{a\sim\pi_\theta}[e^{A(a)/\alpha}]$, and the bound of Equation (1) is $\mathrm{ELBO}(q,\theta)=\mathbb{E}_q[A/\alpha]-D_{\mathrm{KL}}(q\,\|\,\pi_\theta)$, concave in $\theta$ with a closed-form maximizer. We hold $A$ fixed across iterations, as a frozen reward would be, so this is the fixed-signal case of Theorem D.2, in which Equation (2) chains across iterations. The advantage of the current policy, $A-\mathbb{E}_{\pi_{\theta_k}}[A]$, differs from $A$ by a constant, so it gives the same targets and iterates, but it shifts the likelihood curve by that constant at every iteration.
>
> Start at $\theta_k=-1.5$, where $\pi_{\theta_k}=(0.18,\,0.82)$ puts most of its mass on the worse action. The *E-step* of Equation (4) tilts it to $q_{k+1}\propto\pi_{\theta_k}e^{A/\alpha}=(0.62,\,0.38)$, which by the Gibbs variational principle makes the bound touch the likelihood at $\theta_k$. Freezing $q_{k+1}$ and running the *M-step* of Equation (5) slides along that fixed bound to its maximizer, where $\pi_{\theta_{k+1}}=q_{k+1}$. Every exact *M-step* thus moves the logit by $(A_1-A_2)/\alpha=2$, here to $\theta_{k+1}=0.5$, $\log p_\pi(\mathcal{O}{=}1)\big|_{\theta_{k+1}}=+0.6048 \;\ge\;\mathrm{ELBO}(q_{k+1},\theta_{k+1})=+0.2449 \;\ge\;\mathrm{ELBO}(q_{k+1},\theta_k) \;=\;\log p_\pi(\mathcal{O}{=}1)\big|_{\theta_k}=-0.2273.$ The bound lies below the likelihood at all $\theta$ and touches it at $\theta_k$, so raising the bound also raises the likelihood. The hollow marker at $\tilde\theta=-0.4$ reaches $\mathrm{ELBO}=+0.1458$, short of the attainable $+0.2449$, yet its dotted guide meets the likelihood at $+0.2709$, above the $-0.2273$ it set out from. At $\theta_{k+1}$ the *E-step* rebuilds the target as $q_{k+2}$, which raises the bound vertically at fixed $\theta$, from $+0.2449$ to $+0.6048$, and the second *M-step* then slides to $\theta_{k+2}$.

The loop of Figure 1 has early roots in model-based planning and control. Toussaint and Storkey (2006) carried the formulation of Dayan and Hinton (1997) from immediate reward to MDPs, with an EM algorithm that maximizes the discounted expected return without fixing a horizon and admits any inference method in the *E-step*, and Toussaint (2009) applied approximate inference to robot trajectory optimization. Rawlik et al. (2012) then showed that repeatedly projecting the KL-regularized posterior onto policies under the true dynamics, with the prior reset to the previous policy as in Figure 1, drives the expected cost to the optimum, whereas iterating the exact posterior yields risk-seeking control.

These works belong to the broader control-as-inference line, in which Kappen et al. (2012) reduce KL-regularized control to inference in a graphical model. The maximum-entropy branch of this line runs from Ziebart (2010) to soft actor-critic (Haarnoja, Zhou, Abbeel, et al. 2018), as reviewed by Levine (2018). Within that line, the loop of Figure 1 anchors the KL on the previous policy, scores actions by the one-step values $Q^{\pi_k}$, and projects by the forward KL. Soft actor-critic makes all three choices the other way. With the KL anchored on the previous iterate, the non-parametric update is KL-regularized policy iteration, which is policy mirror descent with step size $1/\alpha$ (Geist et al. 2019; Vieillard et al. 2020). Xiao (2022) and Lan (2023) prove its improvement and convergence rates under exact and inexact evaluation. O’Donoghue et al. (2020) show that the framing ignores the agent’s uncertainty about the environment and can explore poorly even in simple problems.

## 4 The Canonical EM Loop

> **Figure 1.** The *materialize-then-project* EM Policy Optimization (EM-PO) loop. The *E-step* builds the target $q^\star$ from $\pi_k$ via Equation (4). The *M-step* projects it onto $\pi_\theta$ via Equation (5) and the updated policy becomes the next E-step’s anchor.
>
> *E-step*: target, $q^\star\!\propto\!{\pi_k}\,{e^{A/\alpha}}$.
>
> *M-step*: projection, fit $\pi_\theta$ to $q^\star$.
>
> The methods (anchors and advantages):
>
> - RWR to REPS:
>
>   - **RWR**: ${\pi_k}\,{e^{r(s,a)/\alpha_k}}$ (immediate reward)
>
>   - **LAWER**: $\pi\propto{e^{\bar A/\alpha'}}$, $\bar A$ standardized (learned $Q$, FQI)
>
>   - **PoWER**: ${p_\theta(\tau)}\,{R(\tau)}$, episodic return (parameter noise)
>
>   - **REPS**: ${\mu(s,a)}\,{e^{A_V/\alpha}}$ (Bellman error, linear $V$)
>
>   - **AC-REPS**: ${e^{A/\alpha}}$, $A$ from a learned critic (preference reward)
>
> - MPO branch:
>
>   - **MPO**: ${\pi_k}\,{e^{Q^{\pi_k}/\alpha}}$, $\alpha$ from a KL dual (Retrace critic)
>
>   - **Decoupled MPO**: ${\pi_k}\,{e^{Q^{\pi_k}/\alpha}}$ (non-Gaussian)
>
>   - **RHPO**: ${\pi_k(a\mid s,i)}\,{e^{\hat Q(s,a,i)/\alpha}}$ (per task $i$)
>
>   - **V-MPO**: ${\pi_k}\,{e^{A/\alpha}}$, $n$-step $A$ (top half of batch)
>
>   - **MO-MPO/MO-V-MPO**: ${\pi_k}\,{e^{Q_j/\alpha_j}}$ per objective $j$
>
>   - **MoG-MPO**: ${\pi_k}\,{e^{Q/\alpha}}$, $Q$ a MoG mean (distributional critic)
>
> - off-policy and offline:
>
>   - **MARWIL**: ${\mu}\,{e^{A^\mu/\alpha}}$ (normalized $A$)
>
>   - **AWR**: ${\mu_k}\,{e^{A^{\mu_k}/\alpha}}$ (return minus learned $V$)
>
>   - **AWAC**: ${\mu}\,{e^{A^{\pi_k}/\alpha}}$ (TD critic, fixed $\alpha$)
>
>   - **QWR**: ${\mu}\,{e^{(Q^\mu-\hat V^\mu)/\alpha}}$ (counterfactual $\hat V$)
>
>   - **IQL**: ${\mu}\,{e^{(Q-V_\psi)/\alpha}}$ (expectile $V_\psi$)
>
>   - **ICQ**: ${\mu}\,{e^{Q/\alpha}}/Z(s)$ (in-sample, multi-agent)

In this section we present mainly methods for control and robotic tasks, which are the earliest and most canonical *materialize-then-project* (Figure 1) methods. We will see the transition of EM into the policy optimization reinforcement learning setting and its application to simple policies and to more general classes such as mixtures of Gaussians and transformers.

The EM view of reward maximization traces to the relative payoff procedure of Hinton (1989), which Dayan and Hinton (1997) proved is a form of the EM algorithm (Dempster et al. 1977). Peters and Schaal (2007) cast immediate-reward policy search as an EM problem in their **Reward-weighted regression** (RWR) method. The transformed objective inserts a strictly monotonic reward map $U_\alpha$ so the weighted reward is an (improper) likelihood,

$$
J_U(\theta) = \mathbb{E}_{p(s)}\,\mathbb{E}_{\pi_\theta(a\mid s)}\!\big[U_\alpha(r(s,a))\big],
  \qquad U_\alpha(r)=\alpha^{-1}e^{r/\alpha},\quad r(s,a)\le 0 . \tag{6}
$$

Their transformation is the adaptive exponential density $U_\alpha(r)=\alpha^{-1}e^{r/\alpha}$ of the cost $-r$, with the scale $\alpha$ re-estimated at every iteration. A variational weight $q$ and Jensen’s inequality yield the lower bound without explicitly invoking a KL divergence. A Lagrange multiplier $\nu$ enforces the normalization $\int q=1$,

$$
\log J_U(\theta)\ \ge\
\underbrace{\mathbb{E}_{q}\!\big[\log\pi_\theta(a\mid s)+\log U_\alpha(r)-\log q\big]}
_{\text{E-step, maximize over }q\ \Rightarrow\ q^\star\propto\pi_\theta U_\alpha}
\ =\ \mathcal{J}(q,\theta,\alpha). \tag{7}
$$

Maximizing $\mathcal{J}$ over $q$ tilts the current policy $\pi_k$, from which the actions are sampled. The leading factor $1/\alpha_k$ is constant across actions and drops from the per-state normalization,

$$
q^\star(a\mid s)\ \propto\ \pi_k(a\mid s)\,\alpha_k^{-1}e^{r(s,a)/\alpha_k}
  \ \propto\ \pi_k(a\mid s)\,\exp\!\big(r(s,a)/\alpha_k\big). \tag{8}
$$

In the *M-step* both the policy and the temperature $\alpha$ are updated. The policy maximizes the $q^\star$-weighted log-likelihood, equivalently the projection $\arg\min_\theta D_{\mathrm{KL}}(q^\star\,\|\,\pi_\theta)$,

$$
\text{(policy update)}\qquad
   \theta_{k+1} = \arg\max_{\theta}\ \mathbb{E}_{s\sim d^{\pi_k},\,a\sim\pi_k}
     \big[\,e^{r/\alpha_k}\,\log\pi_\theta(a\mid s)\,\big], \tag{9}
$$

$$
\text{(temperature update)}\qquad
   \alpha_{k+1} = \arg\max_{\alpha}\ \mathbb{E}_{q^\star}\!\big[\log U_\alpha(r)\big]
     \ =\ \mathbb{E}_{q^\star}[-r]. \tag{10}
$$

The temperature is re-solved once per iteration as the reweighted mean cost. For a Gaussian linear policy $\pi_\theta(a\mid s)=\mathcal{N}\!\big(a\mid \varphi(s)^\top\theta,\ \sigma^2 I\big)$, Equation (9) has a closed-form reward-weighted least-squares solution. Here $\varphi(s)$ is a fixed basis-function (feature) map of the state, so the policy mean $\varphi(s)^\top\theta$ is linear in the parameters $\theta$ while remaining nonlinear in $s$. Neumann and Peters (2008) take the weighted-regression idea into value-based RL with **Locally-Advantage-WEighted Regression** (LAWER), reducing the costly greedy improvement step of fitted Q-iteration (FQI) to a soft-greedy advantage-weighted regression against a learned $Q$. In the *E-step*, the soft-greedy policy is a Boltzmann distribution over the standardized learned critic advantage

$$
\pi(a\mid s)\ \propto\ \exp\!\big(\bar A(s,a)/\alpha'\big),
  \qquad
  \bar A(s,a) = \frac{A(s,a)-m_A(s)}{\sigma_A(s)}, \tag{11}
$$

with $m_A(s)$ and $\sigma_A(s)$ the local mean and standard deviation of the advantage and $\alpha'$ the temperature, with $1/\alpha'$ the greediness. In this form, the exponentiated reward $r(s,a)/\alpha$ of Equation (8) becomes the standardized advantage of a learned $Q$. The value $\hat V$ gets fit by the advantage-weighted regression in the *M-step*, and replaces the greedy improvement of FQI that was intractable in high-dimensional continuous action spaces.

**Policy learning by weighting exploration with the returns** (PoWER) (Kober and Peters 2008) extends the *materialize-then-project* loop from RWR’s immediate-reward case to episodic returns, casting policy improvement as EM with the trajectory as the latent and the return as the evidence. The *E-step* weights all rollouts by their return $R(\tau)$, forming the reward-weighted distribution $p_\theta(\tau)R(\tau)$ that is positive but improper (Dayan and Hinton 1997). The *M-step* matches a new policy to it by minimizing a KL, the episodic generalization of reward-weighted regression. Because a motor primitive is a deterministic controller, PoWER perturbs the primitive’s parameters to induce stochasticity. A rollout executes the perturbed parameters $\theta + \xi_t$ at step $t$, with $\xi_t$ a zero-mean Gaussian, placing exploration in parameter space, not in action space. On a physical robot this is the natural choice because parameter perturbation deforms the trajectory smoothly where action perturbation would produce high-frequency jitter. The update reduces to a $Q$-weighted average of the per-step parameter perturbations

$$
\theta_{k+1} = \theta_k + \frac{1}{Z}\,\big\langle \sum_{t=1}^T \xi_t\, Q^\pi(s_t,a_t,t)\big\rangle_{w(\tau)}, \tag{12}
$$

with $Q^\pi(s_t,a_t,t)=\sum_{\tilde t\ge t} r_{\tilde t}$ the return to go, $\langle\cdot\rangle_{w(\tau)}$ an importance-weighted average that reuses past rollouts and discards those of small weight.

**Relative entropy policy search** (REPS) (Peters et al. 2010) notes that increasing returns by directly optimizing a policy might throw away information that later could prove useful. To deal with this problem, it adds an explicit step constraint that limits how far the update moves from the data. Scoring actions by observed return favors biased solutions that drop the states where poor actions were sampled. Taking the best observed action collapses exploration into premature convergence, which Kakade (2001) traced to regularizing the Euclidean size of the parameter step. REPS instead limits the information lost per update and controls the full state-action distribution. It bounds the relative entropy of the new joint distribution $q(s,a)=d(s)\pi(a\mid s)$ to the previous data distribution $\mu$ while maximizing reward, and it adds a stationarity constraint that preserves the implied state marginal consistent with the dynamics. The stationarity condition is imposed on a small basis of state features $\varphi(s)$ (hand-crafted from positions and velocities in the original robotics setting), so it contributes $\dim\varphi$ equalities in place of $|\mathcal{S}|$. With a multiplier $\alpha$ for the KL bound and a feature-linear value $V(s)=\omega^\top\varphi(s)$ for the stationarity constraint, Lagrangian stationarity gives the *E-step* form

$$
q^\star(s,a)\ \propto\ \underbrace{\mu(s,a)}_{\text{data}}\,\underbrace{\exp\!\big(A_V(s,a)/\alpha\big)}_{\text{Bellman-error tilt}},
  \qquad
  A_V(s,a)=r(s,a)+\mathbb{E}_{s'}[V(s')]-V(s), \tag{13}
$$

the data distribution tilted by the Bellman error $A_V$. $\alpha$ and $\omega$ are obtained jointly by minimizing the convex dual $\mathcal{L}_\alpha(\alpha,\omega)=\alpha\varepsilon_E+\alpha\log\sum_{s,a}\mu(s,a)\exp(A_V(s,a)/\alpha)$. Because the policy is non-parametric, REPS collapses the *E-step* and *M-step* and the *E-step* tilt is the policy. This makes the update exact given $(\alpha,V)$, though not analytic, since $(\alpha,V)$ follow from a numerical convex program.

Its model-free successor, **actor-critic relative entropy policy search** (AC-REPS) (Wirth et al. 2016), repurposes REPS for the common robotics situation where no numeric reward is available and a reward must be hand-tuned. It learns the reward instead from pairwise trajectory comparisons, through a Bayesian estimate of the expert’s utility. While earlier preference-based methods for continuous control needed a known or estimated dynamics model, AC-REPS stays model-free. The *E-step* replaces the feature-linear Bellman error with a per-state advantage from a learned critic under the relative-entropy bound.

**Maximum a posteriori policy optimization** (MPO) (Abdolmaleki, Springenberg, Tassa, et al. 2018) adapts the *materialize-then-project* loop for deep off-policy continuous control learning. Their desiderata were to achieve the scalability, robustness and hyperparameter insensitivity of on-policy algorithms, without sacrificing the data-efficiency of value-based off-policy algorithms. On-policy trust-region policy gradient based methods such as TRPO and PPO are robust, scalable, and need modest hyperparameter tuning, but are sample-inefficient. Off-policy value-gradient methods, built on experience replay and a learned value function, are more data-efficient but harder to tune. MPO reuses off-policy transitions from a replay buffer through a learned action-value critic and achieves the robustness and hyperparameter insensitivity by bounding the policy change in the *E-step* and the *M-step*. It conditions on an optimality event $\mathcal{O}$ with trajectory likelihood $p(\mathcal{O}{=}1\mid\tau)\propto\exp(\sum_t r_t/\alpha)$ and lower-bounds the log-likelihood of optimality by the evidence lower bound,

$$
\begin{aligned}
    \underbrace{\log\!\int p_\pi(\tau)\,p(\mathcal{O}{=}1\mid\tau)\,d\tau}_{ \log p_\pi(\mathcal{O}{=}1)}
    \;\ge\; \underbrace{\int q(\tau)\Big[\log p(\mathcal{O}{=}1\mid\tau) + \log\tfrac{p_\pi(\tau)}{q(\tau)}\Big]\,d\tau}_{\mathbb{E}_q\!\big[\sum_t r_t/\alpha\big] - D_{\mathrm{KL}}(q(\tau)\,\|\,p_\pi(\tau)) \,=\, \mathcal{J}(q,\pi)}.
  \end{aligned} \tag{14}
$$

The *E-step* does not maximize $\mathcal{J}$ over whole trajectories, which would require soft-optimal values. It optimizes $q$ at a single step against a learned off-policy critic $Q^{\pi_k}$, estimated with Retrace (Munos et al. 2016) and held fixed, giving $q^\star(a\mid s)\propto\pi_k(a\mid s)\exp(Q^{\pi_k}(s,a)/\alpha)$. MPO calls this a partial *E-step*. The target acts soft-optimally for one step and follows $\pi_k$ thereafter, so it improves $\mathcal{J}$ without maximizing it, which is the one-step relaxation of Section 3. MPO does not fix the temperature $\alpha$ of the optimality likelihood but solves for it every step as the dual variable of a KL budget $\varepsilon_E$, minimizing the convex dual function

$$
\mathcal{L}_\alpha(\alpha) = \alpha\varepsilon_E + \alpha\,\mathbb{E}_{s}\!\big[\log\mathbb{E}_{a\sim\pi_k}\exp(Q^{\pi_k}(s,a)/\alpha)\big]. \tag{15}
$$

The *M-step* maintains the weighted-MLE projection $\min_\theta D_{\mathrm{KL}}(q^\star\,\|\,\pi_\theta)$ but adds a KL trust region $D_{\mathrm{KL}}(\pi_k\,\|\,\pi_\theta)<\varepsilon_M$. The trust region corresponds to a Gaussian prior on $\theta$ centered at the previous policy, turning the *M-step* into a per-iteration maximum-a-posteriori estimate and bounding the parametric step. The *E-step* target and the temperature dual are estimated over a finite set of actions sampled from $\pi_k$ per state. They make an empirical observation that better results are achieved by splitting the KL trust region into two constraints that bound the mean and covariance contributions separately, following the decoupled trust regions of stochastic search (Abdolmaleki et al. 2017). For a Gaussian policy $\pi_\theta(\cdot\mid s)=\mathcal{N}\!\big(m_\theta(s),\Sigma_\theta(s)\big)$ with old policy $\pi_k(\cdot\mid s)=\mathcal{N}\!\big(m_k(s),\Sigma_k(s)\big)$, the two terms are KLs to the old policy with the other parameter group frozen at the old value, and both receive their own budget and multiplier in the Lagrangian of the weighted-MLE projection

$$
\begin{aligned}
  &D^{m}_{\mathrm{KL}}(\theta) = \mathbb{E}_{s}\!\left[D_{\mathrm{KL}}\!\big(\pi_k(\cdot\mid s)\,\big\|\,\mathcal{N}(m_\theta(s),\Sigma_k(s))\big)\right]\le\varepsilon_m,\\
  &D^{\Sigma}_{\mathrm{KL}}(\theta) = \mathbb{E}_{s}\!\left[D_{\mathrm{KL}}\!\big(\pi_k(\cdot\mid s)\,\big\|\,\mathcal{N}(m_k(s),\Sigma_\theta(s))\big)\right]\le\varepsilon_\Sigma,\\
  &\max_\theta\ \min_{\beta_m>0,\;\beta_\Sigma>0}\;
  \mathbb{E}_{a\sim q^\star}\!\big[\log\pi_\theta(a\mid s)\big]
  \;+\;\beta_m\big(\varepsilon_m-D^{m}_{\mathrm{KL}}(\theta)\big)
  \;+\;\beta_\Sigma\big(\varepsilon_\Sigma-D^{\Sigma}_{\mathrm{KL}}(\theta)\big).
\end{aligned} \tag{16}
$$

**Relative-entropy regularized policy-iteration** (Decoupled MPO), a follow-up by Abdolmaleki, Springenberg, Degrave, et al. (2018), extends MPO to a policy iteration scheme, viewing it as a modular three-step scheme of policy evaluation, a local non-parametric *E-step* improvement, and a parametric *M-step* regression. The improvement over MPO is stability in high-dimensional continuous action spaces, where deep policies are otherwise prone to collapse and it generalizes beyond Gaussians (categorical, mixed action spaces).

**Regularized Hierarchical Policy Optimization** (RHPO) (Wulfmeier et al. 2020) adapts MPO for data-efficient multi-task robotics, where the binding cost is physical-robot time. It gives the policy a hierarchical mixture-of-experts form $\pi_\theta(a\mid s)=\sum_{o}\pi_H(o\mid s)\,\pi_L(a\mid s,o)$, with low-level components shared across tasks and a per-task high-level controller that composes them. Off-policy data is reused across tasks and skills without the robot having to relearn behaviors per goal, and easier tasks bootstrap harder ones. The *E-step* is the Q-value tilt $q_{k+1}(a\mid s,i)\propto\pi_k(a\mid s,i)\exp(\hat Q(s,a,i)/\alpha)$ of a shared multi-task critic, applied per task $i$, and the *M-step* decouples the trust region by parameter type, with separate budgets on the high-level categorical (gating) distribution and on the low-level component means and covariances (the low-level bound applied to the KL averaged across components). These decoupled budgets enable cross-task skill reuse while limiting negative interference between tasks.

**V-MPO** (Song et al. 2020) brings MPO’s target-distribution update into the multi-task on-policy setting. It drops the off-policy action-value critic of MPO in favor of advantages formed from $n$-step returns against a learned state-value baseline, with $\mathcal{I}$ the event that the update improves on $\pi_k$ and prior $\log p(\theta)$ acting as the *M-step* trust region

$$
\theta^\star = \arg\max_\theta\big[\log p_\theta(\mathcal{I}{=}1) + \log p(\theta)\big]. \tag{17}
$$

The *E-step* takes the top half of the batch by advantage as the kept set $\tilde{\mathcal{D}}$ and forms $q^\star\propto\pi_k\exp(A/\alpha)$ over it, with $\alpha$ adapted per batch by minimizing the empirical dual $\mathcal{L}_\alpha(\alpha)=\alpha\varepsilon_E+\alpha\log\big[\tfrac{1}{|\tilde{\mathcal{D}}|}\sum_{(s,a)\in\tilde{\mathcal{D}}}\exp\!\big(A(s,a)/\alpha\big)\big]$, evaluated on the same kept set as the weights. The support truncation caps the variance of the weights. The *M-step* writes the projection as a cross-entropy against self-normalized weights $w_i=\exp(A_i/\alpha)/\sum_j\exp(A_j/\alpha)$ over the kept set, and enforces the trust region $D_{\mathrm{KL}}(\pi_k\,\|\,\pi_\theta)\le\varepsilon_M$ through a stop-gradient split that detaches the multiplier from the policy update,

$$
\mathcal{L}_\beta(\theta,\beta) = \mathbb{E}_{x}\Big[\underbrace{\beta\big(\varepsilon_M - \operatorname{sg}[D_{\mathrm{KL}}(\pi_k\,\|\,\pi_\theta)]\big)}_{\text{adapt penalty }\beta} + \underbrace{\operatorname{sg}[\beta]\,D_{\mathrm{KL}}(\pi_k\,\|\,\pi_\theta)}_{\text{pull }\theta\text{ to trust region}}\Big]. \tag{18}
$$

States the *E-step* filtered out still constrain the parametric move because the trust region is evaluated over the full batch. V-MPO’s single-task Atari results replace the LSTM core with a Transformer-XL (Dai et al. 2019), and the near-contemporaneous GTrXL (Parisotto et al. 2020), a gated Transformer-XL, in turn adopts V-MPO as its RL algorithm, both showing the effectiveness of EM on transformer architectures.

Tasks in the real world require balancing multiple objectives and a generic approach to do that is to scalarize the reward vector into one weighted sum. The weights require hand-tuning through trial-and-error across objectives in incompatible units and scales (a sparse task reward, power in kWh, joint torque). **Multi-objective MPO** (MO-MPO) (Abdolmaleki et al. 2020) addresses this issue by combining objectives in distribution space. It treats $N$ objectives in the *E-step* by building one target $q^{(j)}\propto\pi_k\exp(Q_j/\alpha_j)$ per objective $j=1,\dots,N$ with an objective-level temperature $\alpha_j$ and KL budget $\varepsilon_j$, then forming a policy from the combination of these distributions. Preferences are encoded as the relative magnitude of the budgets and made invariant to the objectives’ reward scales. An on-policy, state-value adaptation, **MO-V-MPO** (Abdolmaleki et al. 2020), is also proposed. MO-V-MPO forms one target per objective from $n$-step advantages against a learned baseline, with a KL constraint per objective. Its *M-step* is V-MPO’s forward-KL distillation applied to the per-objective targets.

**MoG-MPO** (Shahriari et al. 2022) revisits Gaussian-mixture distributional critics and refines the value estimate that drives the target, with ablations attributing the gain to certainty-based reweighting of transitions and to the representation learning induced by the distributional loss. It models the whole return distribution $R(s,a)=\sum_{t\ge0}\gamma^t r(s_t,a_t)$, the random return from $(s_0,a_0){=}(s,a)$, with the value $Q(s,a)=\mathbb{E}[R(s,a)]$ as its mean, but passes no more than that mean to the *E-step*. Conventional distributional critics fit that return distribution as a categorical distribution over a fixed grid of atoms, with support bounds and an atom count that must be set in advance. MoG-MPO replaces that categorical representation with a mixture of Gaussians, a continuous density with no fixed support that removes those hyperparameters.

**MARWIL** (Wang et al. 2018) imitates batched data from an unknown behavior policy with the same weighted log-likelihood $\exp(A/\alpha)\log\pi_\theta$, normalizing the advantage by a moving average of its magnitude, and proves that the tilted policy is uniformly as good as the behavior policy. **Advantage-weighted regression** (AWR) (Peng et al. 2019) aims to be simpler than MPO and sharpens RWR with a learned value baseline for lower-variance advantage. It uses model-free return and off-policy data in a simple constrained policy search procedure. The *E-step* tilts the replay distribution $\mu_k$ described below by $\exp(A^{\mu_k}/\alpha)$, with the advantage of $\mu_k$, not of $\pi_k$, because it is estimated from the returns of the stored trajectories against the learned baseline, and the *M-step* is the forward-KL weighted-MLE projection of Equation (5). An iteration reduces to two supervised regressions, one for the value baseline and one for the policy. Off-policy data enters through a First-In-First-Out replay buffer, with a sampling distribution that is a mixture $\mu_k(\tau)=\sum_i w_i\,\pi_i(\tau)$ over the recent policy iterates that produced the stored trajectories.

**Advantage weighted actor critic** (AWAC) (Nair et al. 2020) focuses on offline-to-online learning. It pre-trains on a large offline dataset that may be sub-optimal, then fine-tunes online. Learning from scratch wastes costly real-robot exploration, yet purely offline training cannot keep improving once interaction resumes. Pairing sample-efficient dynamic programming with the weighted-MLE update reuses that offline data while staying implicitly close to it, which means that no explicit behavior-policy constraint is needed and the loop pre-trains offline and fine-tunes online. It replaces the return with a learned off-policy critic trained by temporal-difference learning. The policy update weights by $\exp(A^{\pi_k}/\alpha)$ at a fixed temperature $\alpha$, the advantage from this critic, and samples the buffer directly, without estimating a parametric behavior policy.

**Q-Value Weighted Regression** (QWR) (Kozakowski et al. 2022) adopts AWR’s simple, convergent weighted-MLE losses, which are straightforward to tune, but aims to fix its poor sample efficiency and struggles in high-dimensional, visual observation spaces (extending it to discrete-action Atari). For the limited-data regime it instead forms the baseline by averaging a learned critic over several counterfactual actions per state, $\hat V^\mu(s)=\mathbb{E}_{a\sim\mu(\cdot\mid s)}[Q^\mu(s,a)]$, and the weight becomes $\exp((Q^\mu(s,a)-\hat V^\mu(s))/\alpha)$. The *E-step* is the AWR Boltzmann tilt with this counterfactual-baselined advantage, and the *M-step* projects by the forward-KL weighted MLE as in Equation (5). Sampling several actions per state lets the policy learn from actions the buffer has not seen, which addresses a failure mode of AWR shown by Kozakowski et al. (2022).

**Implicit Q-learning** (IQL) (Kostrikov et al. 2022) inherits AWR’s exponentiated-advantage weighted-MLE projection, calling it advantage-weighted behavioral cloning, but removes the off-distribution query in the value learner that supplies the advantage. The state value $V_\psi(s)$ is fit to a state-conditional upper expectile of $Q_{\hat\theta}(s,a)$ over actions in the buffer,

$$
\mathcal{L}_V(\psi) \;=\; \mathbb{E}_{(s,a)\sim\mathcal{D}}\!\Big[\mathcal{L}_2^\chi\!\big(Q_{\hat\theta}(s,a)-V_\psi(s)\big)\Big],\quad \mathcal{L}_2^\chi(u)=\big|\chi-\mathbf{1}[u<0]\big|\,u^2, \tag{19}
$$

an asymmetric square loss that approximates the in-sample $\max_a Q(s,a)$ as $\chi\to1$, and the action-value critic fits the Bellman target $r+\gamma V_\psi(s')$ on the next state. The fitted Q-iteration max over the policy’s actions is replaced by an in-sample target over the actions the dataset already contains, and neither the critic nor the policy update queries an action off-support. The advantage contributes to the $\exp(A/\alpha)$ *E-step* tilt and weighted-MLE *M-step* projection as in AWR (Section 4).

**Implicit Constraint Q-learning** (ICQ) (Yang et al. 2021) writes the next-state value as a Boltzmann-reweighted average over actions in the buffer, $V(s')\approx\sum_{a'}\tilde w(s',a')\,Q(s',a')$ with $\tilde w(s',a')\propto\exp(Q(s',a')/\alpha)$ normalized over the in-sample next-state actions. The policy step is the weighted-maximum-likelihood projection $\max_\theta\mathbb{E}_{(s,a)\sim\mathcal{D}}[\tfrac{1}{Z(s)}\exp(Q(s,a)/\alpha)\log\pi_\theta(a\mid s)]$ at the shared temperature, with $Z(s)$ the in-sample softmax partition. ICQ decomposes the joint policy for cooperative multi-agent offline RL, with a per-agent weighted-MLE *M-step* on joint actions in the buffer in which every agent’s $Q$ is scaled inside the exponent by a per-agent value-decomposition weight from the critic’s learned Mixer Network, at a temperature shared across agents.

### Discussion

The canonical loop presents policy optimization as a supervised fit. Its weak points are the critic that feeds the regression and the anchor that holds the trust region in place. We then report what our sweeps and ablations showed about tuning and cost in computation. We close with when we would recommend it and useful diagnostics.

***Materialize-then-project*.** The canonical loop turns the policy update into a weighted regression onto a target held fixed for the iteration. MPO adopted it to get the stability and hyperparameter insensitivity of trust-region policy gradients while keeping the data efficiency of a learned off-policy critic. MPO, V-MPO and REPS set the temperature from a KL budget instead of fixing it. Because the regression needs samples and their weights, AWR, AWAC, MARWIL, IQL and ICQ learn from a replay buffer or a fixed dataset. They differ mainly in how they learn the advantage that produces the tilt. The exponential weight of CRR gives the same update, but we place CRR among the exact-projection variants for the binary weight (Section 5.1).

**The tilt amplifies critic error.** The weight is $\exp(\hat A/\alpha)$, so an error $\delta$ in the estimated advantage of a sample multiplies the weight by $e^{\delta/\alpha}$. At a low temperature a small number of overestimated actions can dominate the regression entirely. The temperature trades how sharply the target uses the advantage against how far it trusts the critic. The effective sample size of the normalized weights, $(\sum_i w_i)^2/\sum_i w_i^2$, shows us where we sit on the temperature trade, as it falls when a few samples hold most of the weight. In our V-MPO runs one-step temporal-difference (TD) targets fell behind generalized advantage estimation (GAE) on all three tasks. Monte Carlo returns reached under a third of the GAE return on Humanoid (Appendix C.4), so the estimator matters just as much as the temperature.

**The critic decides what the shared update guarantees.** AWR, AWAC and IQL share their actor update, a weighted MLE onto a behavior policy $\mu$ tilted by $\exp(\hat A/\alpha)$, but their critics estimate the advantages of different policies. Proposition D.18 needs the advantage that tilts the anchor to be the anchor’s own. AWR and MARWIL estimate the advantage from the returns of the data, so it is $A^\mu$. The proposition then bounds a one-step improvement over $\mu$, as Wang et al. (2018) prove directly. AWAC fits a TD critic to the current policy, so the advantage is $A^{\pi_k}$ while the anchor is still $\mu$. The target $q\propto\mu\exp(A^{\pi_k}/\alpha)$ satisfies $\mathbb{E}_q[A^{\pi_k}]\ge\mathbb{E}_\mu[A^{\pi_k}]$, a comparison with $\mu$ and not with $\pi_k$, so at a state where every action of $\mu$ is worse than $\pi_k$ the target is worse than $\pi_k$ at any temperature. The proposition thus does not guarantee improvement over either policy. IQL fits the state value to an expectile $\chi$ of the in-sample $Q$. At $\chi=1/2$ the expectile is the mean, which makes the advantage $A^\mu$, so IQL keeps the guarantee of AWR. As $\chi\to1$, the advantage becomes that of the best policy the data support, so IQL gives up the one-step guarantee for the multi-step improvement of in-sample Q-learning, which Proposition D.18 does not bound.

**Our implementations, sweeps and ablations.** We provide our own single-file implementations of MPO and V-MPO in the supplementary material, together with the scripts and run logs behind Appendix C. PPO, following its 37 implementation details (Huang, Dossa, Raffin, et al. 2022), is the policy-gradient reference. With them, we sweep and ablate five of the code-level optimizations of Section 6 on HalfCheetah, Walker2d and Humanoid, one setting at a time from the methods’ defaults. For both methods, we sweep the *E-step* KL budget, fixed temperatures, the top-$k$ advantage filter and the sync period of the anchor, and ablate advantage standardization. The filter acts on the batch for V-MPO and on the $N$ samples per state for MPO. For V-MPO, we solve the temperature dual exactly by bisection in place of the default single gradient step, and sweep the $\lambda$ of GAE from one-step TD to Monte Carlo returns. Section 6 describes these optimizations and the surveyed methods that use them.

**MPO’s default target was too flat in our runs.** Every change that sharpened MPO’s target beat the default on all three tasks, by $22$ to $96\%$ (Appendices C.2 and C.5). These were a looser budget ($\varepsilon_E=0.5$), a fixed $\alpha=1$ below the $3.7$ to $17.2$ at which the dual settles, and keeping the best quarter or half of the samples per state. The learned dual, MPO’s answer to tuning the temperature, settled where a hand-set temperature beat it. A sharper target also amplifies critic error, so on these tasks the critic was accurate enough for the default to leave return unused. A noisier critic could reverse the ranking. These sweeps cover three tasks with a single-process implementation, a narrower setting than the task suites on which MPO was reported to be insensitive to hyperparameters.

**In V-MPO the budget is an annealing schedule.** At our default budget of $\varepsilon_E=0.05$ (V-MPO used $0.01$ for state-based control) and dual step size, the single gradient step on the dual does not reach the dual’s optimum, so $\alpha$ decays almost linearly from the initial value, with the budget setting the rate of that decay instead of a divergence (Appendix C.2). Solving the dual exactly meets the budget on every batch, yet at the default budget its return stayed within one standard deviation (s.d.) of the default’s on every task. The KL constraint that defines V-MPO’s *E-step* was thus neither enforced by default nor decisive once enforced. The size of the budget mattered more, as the loosest budget, $0.5$, scored lowest on all three tasks under the default update (within one s.d. on Walker2d) and on two under the exact dual. No single change in our sweeps beat our V-MPO defaults on all three tasks. Before attributing a result to the KL budget, compare the realized *E-step* KL with the budget during training.

**The anchor’s sync period can undo the trust region.** The sync period reads as an implementation detail, yet in our MPO it decided between training and collapse. Periods of $5$ to $20$ updates collapsed $25$ of $27$ runs, while periods of $1$, $30$ and the default $200$ trained normally (Appendix C.6). The anchor sync caused the collapse, not the critic-target sync. We trace it to the anchor moving faster than the covariance multiplier adapts. The covariance KL then stayed far above its budget while the standard deviation of the policy ran to the upper bound. A trust region stated as a constraint thus depends on a hyperparameter outside its own budget. V-MPO degraded more gently, with the longest period lowest on all three tasks (within one s.d. on Humanoid). We recommend reporting the sync period beside the trust-region budgets. For Gaussian policies with a decoupled trust region, tracking the covariance KL and the standard deviation of the policy shows whether the trust region holds.

**Sample efficiency comes at the cost of computation.** Every MPO update samples $N$ actions per state from the anchor, evaluates the critic on all of them, and solves a dual for the temperature, with two more multipliers for the decoupled trust region. The usual plot of return against environment steps does not show this cost. Timed on one machine, our MPO needs $2$h for $1$M steps, while V-MPO completes $20$M steps in $35$ min to $1.6$h (Table 14). Per environment step MPO is well ahead of PPO on HalfCheetah and Humanoid, but after one hour it leads on HalfCheetah, with V-MPO ahead on Humanoid and PPO on Walker2d. With many distributed actors, as in the original MPO and V-MPO (Hoffman et al. 2020), the speeds change, yet the ranking still depends on which resource a comparison holds fixed. We recommend reporting both.

**When to choose the canonical loop.** We would choose MPO, with its $Q$-critic, when interaction costs more than computation, as on the physical robots of RHPO and AWAC. With cheap, parallel simulation, V-MPO had the defaults that held up best in our sweeps and the highest return per hour on Humanoid. With a fixed dataset, IQL and ICQ avoid querying actions outside the data, while AWAC suits pre-training offline before fine-tuning online. AWR and MARWIL keep a guarantee relative to the behavior policy (Appendix D.6) because their advantage is that of the behavior policy, as is that of IQL at $\chi=1/2$. We would avoid a low temperature when the critic is unreliable, and MPO wherever computation per update, not interaction, is the binding cost.

## 5 Modifications to the Canonical Loop

The *materialize-then-project* loop repeats two moves, an *E-step* that tilts the current policy into an advantage-weighted Boltzmann target and an *M-step* that projects that target back onto the policy by forward-KL weighted MLE (Section 4). The exact-projection variants (Section 5.1) keep the weighted-MLE projection and reshape the *E-step* target, what the exponent scores and what the reweighting multiplies, and we begin to cross from control into language-model alignment. The zero-temperature methods (Section 5.2) take the temperature to zero, collapsing the tilt into a hard accept-if-correct gate and the *M-step* into unweighted supervised fine-tuning (SFT) on the accepted set. The loop then samples responses from the policy, keeps those that pass the check, and fine-tunes the policy on the kept set, which is the form EM takes for reasoning with verifiable answers. The non-weighted-MLE methods (Section 5.3) keep the scalar Boltzmann *E-step* but project by something other than a detached-weight forward KL, a reverse-KL mode-seeking fit, a general $f$-divergence, or a forward-KL fit augmented by a term it cannot express, and the section closes with two boundary cases whose update is a clipped-ratio policy-gradient surrogate. The generative-policy methods (Section 5.4) change the policy class and keep the loop, taking $\pi_\theta$ to be a diffusion or flow-matching model. The log-density $\log\pi_\theta$ is intractable, hence the exact weighted-MLE projection gives way to a weighted matching loss, the *M-step* for generative policies. Some methods modify both steps, and we place them by their most distinctive change. Figures 2, 3, 4 and 5 map the four families onto the canonical loop.

We include a method if it builds a target distribution over actions or responses and then fits the policy to it. The target can be a set of weighted samples, a closed-form weight or a density, and the fit is open in the divergence or regression loss, extra terms and gradient estimator. A policy-gradient step on the return, or a clipped-ratio surrogate of it, does not fit a target, even when a KL term in the objective implies one. A method whose variants differ in the structure of their update is placed by the variant that departs from the canonical loop, and the family label refers to that variant. Table 4 lists the members of every family, followed by the boundary cases, the methods we do not include, and those that appear only as contrasts.

### 5.1 Exact-Projection Variants

> **Figure 2.** Modifications to the Canonical Loop: Exact-Projection Variants.
>
> *E-step*: target reshaped, from $q^\star\!\propto\!{\pi_k}\,{e^{A/\alpha}}$.
>
> *M-step*: projection kept, fit $\pi_\theta$ to $q^\star$.
>
> The methods (reshaped targets):
>
> - **RAML**: $q(y\mid y^{\mathrm{gt}})\propto{e^{r(y,y^{\mathrm{gt}})/\alpha}}$ (label-built, fixed target)
>
> - **MCTS-RPO**: $\bar q={\pi_k}\cdot{\alpha_N/(\nu-Q)}$ (visit-count $\alpha_N$)
>
> - **CRR**: $q^\star\propto{\mu}\,{\mathbf{1}[A>0]}$ (sign-gate variant)
>
> - **DAR**: $q^\star\propto{\pi_{\mathrm{ref}}^{\alpha_{\mathrm{ref}}/\alpha}\,\pi_k^{\alpha_{\mathrm{iter}}/\alpha}}\,{e^{A/\alpha}}$ ($\alpha=\alpha_{\mathrm{ref}}+\alpha_{\mathrm{iter}}$)
>
> - **LPO**: $w^\star_i\propto{\tilde\pi_{k,i}}\,{e^{R_i/\alpha}}$ on the $K$ samples ($\tilde\pi_k$ reweighted by $\pi_k/\pi_b$)
>
> - **TPO**: $q_i\propto{\pi_k(y_i\mid x)}\,{e^{u_i/\alpha}}$ on the $K$ samples (group-standardized $u_i$)

These methods keep a forward-KL (weighted-MLE or distillation) projection but reshape the *E-step* target and as such are best characterized by what enters the exponent and what the reweighting multiplies, or by the function that replaces the exponential. We will observe the transition of EM from control into language-model alignment, including online learning and verifiable-reward training. Figure 2 maps the variants’ reshaped targets onto the loop.

**Reward-augmented maximum likelihood** (RAML) (Norouzi et al. 2016) comes from neural structured prediction, but performs a *materialize-then-project* pass on a supervised signal, since the target is built from the label, with no dependence on the current policy. For a ground-truth label $y^{\mathrm{gt}}$ the *E-step* forms

$$
q(y\mid y^{\mathrm{gt}};\alpha) \;=\; \frac{1}{Z(y^{\mathrm{gt}})}\,\exp\!\Big(\frac{r(y,y^{\mathrm{gt}})}{\alpha}\Big). \tag{20}
$$

Here, $r$ is a task reward scoring closeness to $y^{\mathrm{gt}}$ (negative edit distance, a stand-in for the BLEU or error metric) and $\alpha$ is fixed. The model then trains by the forward $\min_\theta D_{\mathrm{KL}}(q\,\|\,p_\theta)$, weighted MLE on payoff samples. As $\alpha\to0$ the payoff focuses on $y^{\mathrm{gt}}$ and the *M-step* reduces to ordinary maximum likelihood on $y^{\mathrm{gt}}$. Norouzi et al. (2016) draw the forward-versus-reverse-KL contrast that separates this family from the reverse-KL methods of Section 5.3, since entropy-regularized RL minimizes the reverse mode-seeking $D_{\mathrm{KL}}(p_\theta\,\|\,q)$.

Grill et al. (2020) (**MCTS-RPO**) propose that Monte Carlo Tree Search (MCTS) performs an approximate regularized-policy-optimization *E-step*, and they replace the approximation with a closed-form target that no longer waits on visit counts to accumulate and stays accurate at small simulation budgets. Particularly, MCTS applies the hand-crafted predictor upper-confidence bound for trees (PUCT) (Rosin 2011) rule to select an action by its value estimate plus a bonus proportional to the network prior and decaying in the action’s visit count, then reads the improved policy off the visit counts, the recipe of AlphaZero and MuZero (Schrittwieser et al. 2020) that Grill et al. (2020) build on.

Expert Iteration (Anthony et al. 2017) trains an apprentice network to imitate a tree-search expert that searches with the apprentice as the prior, and Dual Policy Iteration (Sun et al. 2018) analyzes such loops as approximate policy iteration over two policies, a slow planner improved with guidance from a fast reactive policy that is in turn fit to it by supervised learning. In our terms the planner’s output is the *E-step* target and the imitation is the *M-step*.

Regularizing toward the network prior $\pi_k$, the *E-step* reverses the argument order of the KL relative to the Boltzmann tilt,

$$
\bar q \;=\; \arg\max_{y}\Big\{\,\sum_a Q(s,a)\,y(a) \;-\; \alpha_N\, D_{\mathrm{KL}}\!\big(\pi_k(\cdot\mid s)\,\big\|\, y\big)\Big\}, \tag{21}
$$

which by Lagrangian stationarity gives a reweighting of the prior by a rational function of $Q$,

$$
\bar q(a\mid s) \;=\; \alpha_N\,\frac{\pi_k(a\mid s)}{\nu - Q(s,a)}, \tag{22}
$$

with $\nu>\max_a Q(s,a)$ the normalizer. The temperature follows a visit-count schedule, decreasing with the simulation budget, weakening the pull toward the prior as the tree accumulates evidence. $\bar q$ is the $\bar\pi$ of Grill et al. (2020), used here as the *E-step* target. Their result is that PUCT’s smoothed visit distribution $\hat\pi(a\mid s)=(1+N(s,a))/(|\mathcal{A}|+\sum_b N(s,b))$ tracks $\bar\pi$, never exceeding it on the selected action and rising toward it by $O(1/N)$ per simulation, and when the search $Q$-values are held fixed the gap is bounded by $\|\bar\pi-\hat\pi\|_\infty\le(|\mathcal{A}|-1)/(|\mathcal{A}|+N)$, the best a distribution on the grid of multiples of $1/N$ can achieve. The *M-step* distills $\bar q$ onto $\pi_\theta$ by the forward KL $\min_\theta D_{\mathrm{KL}}(\bar q\,\|\,\pi_\theta)$, and Grill et al. (2020) report that distilling the target beats training on visit counts.

**Critic-regularized regression** (CRR) (Wang et al. 2020) sets out to fix the failure of off-policy RL on a fixed dataset. The problem is that the critic’s Bellman target queries the policy for actions beyond the buffer, on which the critic was not trained and which it tends to overestimate, so the policy collapses onto those out-of-distribution actions. CRR’s policy update is a regression onto actions in the buffer, weighted by the critic. This keeps the policy, and with it the actions at which the critic’s target queries it, close to the dataset’s support. It is the offline counterpart of AWR (Section 4). The anchor is a fixed dataset $\mathcal{D}$ collected by a behavior policy $\mu$ that does not move, but the target is not static, because the advantage that tilts the anchor is re-estimated as the critic and the policy change. The advantage comes from a learned distributional critic against a sample baseline $A(s,a)=Q(s,a)-\tfrac1N\sum_{j} Q(s,a_j)$, $a_j\sim\pi_\theta$, so it is the advantage of the current policy, not of $\mu$. The projection $\max_\theta\mathbb{E}_{(s,a)\sim\mathcal{D}}[h(A)\,\log\pi_\theta(a\mid s)]$ admits two weights. The exponential $h=\exp(A/\alpha)$ gives the tilt $q^\star(a\mid s)\propto\mu(a\mid s)\exp(A(s,a)/\alpha)$ with the weighted-MLE projection, which is the canonical update of AWAC and IQL (Section 4), a behavior anchor tilted by a learned advantage. The binary $h=\mathbf{1}[A>0]$ instead replaces the exponential by a sign gate on the learned advantage, which keeps the actions of the data that the critic ranks above the current policy and discards the size of their advantage. This reduces the *M-step* to unweighted SFT on the positive-advantage subset. The gate resembles the accept-if-correct gate of Section 5.2, but it thresholds a learned advantage that is re-estimated at every iteration, not a fixed check, and it filters the actions of a fixed dataset rather than samples of the policy. We place CRR in this section by the binary weight, which reshapes the tilt, while the exponential weight belongs to the canonical loop (Section 5). On top of CRR the paper builds the **Critic Weighted Policy** (CWP), an acting-time step that draws several actions from the trained policy and resamples one in proportion to $\exp(Q/\alpha)$.

We now expand the application of EM from control into language-model alignment. **Direct advantage regression** (DAR) (He et al. 2025) is a weighted SFT loss that raises the log probability of sampled responses by a weight exponential in their advantage. It is an RL-free alternative to PPO-style online RLHF (Schulman et al. 2017). While the off-policy direct preference-optimization objectives such as DPO (Rafailov et al. 2023) fit a fixed offline preference set, DAR draws samples from the current policy, and optimizes a geometric mixture of the two anchors tilted by advantage,

$$
\mathcal{J}_{\text{DAR}}(\pi_\theta;\pi_{\mathrm{ref}},\pi_k)=\max_{\pi_\theta}\;
\mathbb{E}_{x\sim\mathcal{D},\,y\sim\pi_\theta(\cdot\mid x)}\!\big[A(x,y)\big]
-\alpha_{\mathrm{ref}}\,D_{\mathrm{KL}}\!\big[\pi_\theta\|\pi_{\mathrm{ref}}\big]-\alpha_{\mathrm{iter}}\,D_{\mathrm{KL}}\!\big[\pi_\theta\|\pi_k\big]. \tag{23}
$$

The *E-step* regularizes against a fixed reference $\pi_{\mathrm{ref}}$ and the iterate $\pi_k$ at the combined temperature $\alpha=\alpha_{\mathrm{ref}}+\alpha_{\mathrm{iter}}$,

$$
q^\star(y\mid x) = \frac{1}{Z(x)}\, \underbrace{\pi_{\mathrm{ref}}(y\mid x)^{\alpha_{\mathrm{ref}}/\alpha}}_{\text{reference}}\, \underbrace{\pi_k(y\mid x)^{\alpha_{\mathrm{iter}}/\alpha}}_{\text{iterate}}\, \underbrace{\exp\!\Big(\frac{A(x,y)}{\alpha}\Big)}_{\text{advantage tilt}}. \tag{24}
$$

The advantage is group-mean-baselined and standardized. The *M-step* is the weighted-MLE projection with importance weight under samples from $\pi_k$, where the fixed-reference KL holds the policy near $\pi_{\mathrm{ref}}$ to curb reward hacking and the anchor KL bounds all updates for stable improvement.

**Listwise Policy Optimization** (LPO) (Qu et al. 2026) brings the group-relative family of verifiable-reward language-model training into the loop by confining the *E-step* to the finite set of sampled responses. For a prompt $x$ with $K$ sampled responses it replaces the full response space with the empirical simplex $\Delta^{K-1}$ and poses the per-prompt proximal objective $\max_{w\in\Delta^{K-1}}\sum_i w_iR_i-\alpha D_{\mathrm{KL}}(w\,\|\,\tilde\pi_k)$, anchored on $\tilde\pi_k$ with $\tilde\pi_{k,i}\propto\pi_k(y_i\mid x)/\pi_b(y_i\mid x)$, the pre-update policy renormalized over the candidates by its likelihood ratio to the behavior policy $\pi_b$. The solution is the listwise Boltzmann tilt

$$
w^\star_i \;\propto\; \tilde\pi_{k,i}\,\exp(R_i/\alpha), \tag{25}
$$

which is the *E-step* target of Equation (4) with anchor and tilt both restricted to the candidate set, and with $\alpha$ an explicit trust-region temperature rather than a by-product of advantage normalization. The *M-step* projects the listwise policy onto $w^\star$ under a chosen divergence, developed both in the forward-KL form of Equation (5) and in a reverse-KL form belonging to Section 5.3. At the on-policy point the group-relative policy gradient coincides with the gradient of that reverse-KL projection, so the group-relative *weight* and the materialized *target* are two views of one object. They further prove a performance bound on the listwise reward. The gain is the Jeffreys divergence between target and anchor, and the penalty is linear in the total-variation error of the projection. As $K\to\infty$ the empirical simplex recovers the KL-regularized objective of Section 3.

**Target Policy Optimization** (TPO) (Kaddour 2026) builds the target from the group-standardized rewards $u_i$ of group relative policy optimization (GRPO) (Shao et al. 2024). The target $q_i\propto\pi_k(y_i\mid x)\exp(u_i/\alpha)$ solves the proximal objective above with $u_i$ in place of $R_i$ and with $\pi_k$ renormalized over the candidates in place of $\tilde\pi_k$, and at the default $\alpha=1$ the temperature on raw rewards is their within-group standard deviation, the by-product of normalization. The *M-step* is cross-entropy against $\pi_\theta$ renormalized over those candidates, the forward-KL form of LPO’s projection, and the gradient vanishes once the policy matches the target.

#### Discussion

The choice of where the target comes from, regardless of the KL projection, decides what the variant can guarantee. The guarantees in this family are fragile to the implementation details practitioners add. For the sampled-response methods that carry the loop into verifiable-reward training, they stop at the sampled responses.

**The source of the target sets the ceiling.** These variants keep the canonical projection and change what the target is built from. The source caps what the loop can reach. A target built from the label, as in RAML, can at best reproduce the label smoothed by the reward. A target over a fixed dataset, as in CRR, is bounded by the support of that dataset. A tree search, as in MCTS-RPO, can improve on the policy but spends a search on every target. A frozen reference mixed with the iterate, as in DAR, trades improvement against staying near the reference. The $K$ sampled responses of LPO and TPO are the cheapest source and the most local, as the target reweights what the policy already produced and cannot add to it.

**Implementation choices break the fixed-signal result.** Theorem D.2 covers two methods, RAML and DAR, both in a limited sense. RAML builds the target from the label and keeps it fixed, so the guarantee concerns fitting that one target, not improving on it. DAR meets the fixed-signal condition with a frozen reward model, except that batch standardization rescales the signal at every iteration, weight clipping replaces the exact *E-step* target, and the *M-step* takes a few stochastic gradient steps that need not ascend. These implementation choices thus remove DAR from the result that would otherwise describe it. This pattern recurs in the zero-temperature and generative families (Sections 5.2 and 5.4).

**Guarantees on $\Delta^{K-1}$ are guarantees on the sample.** LPO and TPO restrict the target to the sampled responses. The bound that Qu et al. (2026) prove for LPO holds for the listwise objective on $\Delta^{K-1}$, reaching the full response space as $K\to\infty$, so the cost of a finite $K$ is not quantified (Section 7). We see this as the central open problem of the family, since the target cannot place mass on a response the policy did not sample, however good that response would be.

**Standardization ties the temperature to the group.** LPO’s formulation makes the temperature an explicit trust-region parameter on raw rewards, though its experiments set it to the temperatures implied by existing advantage normalizations, namely the within-group standard deviation of GRPO, the within-group mean reward or $1$. TPO tilts group-standardized rewards at the default $\alpha=1$. The effective temperature of TPO on raw rewards is then the within-group standard deviation, which changes from prompt to prompt. With a binary verifier, the sharpness of the target then depends on the success rate of the group. With $K=8$ and the anchor uniform over the group, a group with one correct response puts $75\%$ of the target on it, $1.02$ nats from the anchor, while an evenly split group sits $0.33$ nats from the anchor and a group with one incorrect response $0.11$ nats. The prompts the policy rarely solves thus receive the sharpest targets. In our control runs, the closest analogue of the choice of TPO is $z$-scoring the $Q$ of MPO over the samples per state. At a fixed $\alpha=1$ it scored $2$ to $9\%$ below raw $Q$, within one s.d. on Humanoid. Both beat MPO’s learned dual at the default budget on all three tasks (Appendix C.3). For MPO, an explicit temperature thus has a slight edge over standardization, an edge that language-model training has yet to test.

**Check the support of the target.** A useful check whether reshaped target is normalized over the intended support. A guarantee proved for the reshaped target holds on that support, such as the sampled candidates of LPO, not on the full space. The indicator weight $\mathbf{1}[A>0]$ of CRR keeps the sign of the advantage and discards its size. The spread of the advantage among the kept samples shows how much information the indicator discards. When the rewards are standardized, as in TPO, the within-group standard deviation of the raw rewards is the effective temperature and is worth logging.

**When to choose an exact-projection variant.** We would choose a sampled-response method for verifiable-reward language-model training, where the target must come from the policy’s own samples. We would set the temperature explicitly, where LPO leaves it untuned and TPO sweeps it as a multiple of the within-group standard deviation. We would log the effective temperature if the rewards are standardized. CRR suits a fixed dataset whose support already contains good actions, with the indicator weight when the magnitudes of the critic’s advantages are not trusted. We would use MCTS-RPO for discrete actions with a model to search, where a search per target is affordable. RAML and DAR are appropriate where staying near a label or a reference matters more than improving past it, such as structured prediction and RLHF under the risk of reward hacking. We would not rely on the guarantees of this family wherever a standardization or a finite candidate set sits between the signal and the target.

### 5.2 Zero-Temperature EM

> **Figure 3.** Modifications to the Canonical Loop: Zero-Temperature EM.
>
> *E-step*: hard gate, $\hat q\!\propto\!{\pi_k}\,{\mathbf{1}[\mathrm{correct}]}$.
>
> *M-step*: unweighted SFT, on the accepted set.
>
> The methods (hard gates):
>
> - **STaR**: $\hat q\propto{\pi_k}\,{\mathbf{1}[\mathrm{answer}(y)=a^{\mathrm{gt}}]}$ (rationalizes unsolved)
>
> - **TRICE**: targets the posterior $p_\theta(z\mid y,x)$ $+$ control variate
>
> - **RAFT**: ${\text{reward best-of-}K\text{ per prompt}}$, uniform SFT
>
> - **GVM-RAFT**: ${\text{keep correct}}$ under budgets $N_i\propto\|g_i\|/\sqrt{p_i}$ (gradient-variance allocation)
>
> - **ReST$^{\mathrm{EM}}$**: $\hat q\propto{\pi_k}\,{\mathbf{1}[\mathrm{correct}]}$ (fine-tunes the base afresh)
>
> - **REST-PG**: ${\text{LLM-judge gate}}$ judge-reward-weighted SFT
>
> - **M-STaR**: ${\text{PRM top-}K\text{ rerank inside the gate}}$ (multimodal)
>
> - **FEM**: $\hat q\approx p(z\mid x,a^{\mathrm{gt}})$, the rationale posterior (compares three proposals)
>
> - **EM-NeSy**: $q\propto{p_{\theta_k}(z\mid x)}\,{p(a^{\mathrm{gt}}\mid z)}$ (symbolic program, belief propagation)

The zero-temperature methods replace the exponential weight of the *E-step* with a hard gate and the *M-step* with unweighted SFT on the accepted set. For a binary reward such as the correctness of a verifiable answer, the gate is the $\alpha\to0^+$ limit of the tilt. This gate is also the exact posterior under the likelihood $p(\mathcal{O}{=}1\mid y)=\mathbf{1}[\mathrm{correct}]$, with no limit taken. For a graded reward, the $\alpha\to0^+$ limit keeps the single best response, which is the best-of-$K$ selection of RAFT. A fixed threshold $\kappa$ gives the gate of the binary reward $\mathbf{1}[r\ge\kappa]$. Keeping the top $k>1$ responses is not a limit of the tilt (Lemma D.11). Like the gate, it still reweights $\pi_k$ by a nondecreasing function of the reward. Proposition D.18 requires this property for the improvement bound.

That SFT is the forward-KL weighted-MLE projection as in Equation (5) with the weight $\exp(A^{\pi_k}/\alpha)$ collapsed to the indicator $\mathbf{1}[\,\mathrm{correct}\,]$. The target $\hat q\propto\pi_k\mathbf{1}[\mathrm{correct}]$ is $\pi_k$ renormalized on the accepted set, not uniform over it. Filtering samples of $\pi_k$ is rejection sampling, so the accepted responses are exact draws from $\hat q$, and equal weights on the sampled accepted responses are the Monte Carlo estimate of $\mathbb{E}_{\hat q}[\log\pi_\theta]$ for every prompt. Equal weights on a pooled batch of accepted responses give every prompt a total weight proportional to its acceptance rate.

**Self-Taught Reasoner** (STaR) (Zelikman et al. 2022) applies the loop to reasoning with verifiable answers. It greedily decodes traces, retains those reaching the correct answer ($\hat q\propto\pi_k\mathbf{1}[\mathrm{answer}(y)=a^{\mathrm{gt}}]$), and SFTs on them, restarting all rounds from the base pretrained model to limit overfitting. STaR does not present explicitly as EM. It derives this update as a policy gradient on the expected correctness,

$$
J(\theta)=\mathbb{E}_{x}\,\mathbb{E}_{y\sim\pi_\theta(\cdot\mid x)}\!\big[\mathbf{1}[\mathrm{answer}(y){=}a^{\mathrm{gt}}]\big],
  \qquad
  \nabla_\theta J=\mathbb{E}_{y\sim\pi_\theta}\!\big[\mathbf{1}[\mathrm{answer}(y){=}a^{\mathrm{gt}}]\,\nabla_\theta\log\pi_\theta(y\mid x)\big], \tag{26}
$$

where the indicator zeroes the score function on all traces that miss $a^{\mathrm{gt}}$. That gradient ascends the marginal likelihood of a correct answer. If the traces are sampled from $\pi_k$, the loop is the zero-temperature EM step. With equal total weight on the accepted samples of every prompt, it ascends the summed log-probability of acceptance. With the accepted samples pooled, as in STaR, it ascends the log of the expected acceptance rate (Appendix D.6). Keeping the correct traces is the accept-if-correct gate of the *E-step*, and SFT on them is the *M-step* forward-KL projection onto $\hat q$. For problems no trace solves, it generates a trace conditioned on the known answer, enriching the support and preventing it from narrowing onto already-solvable problems. Singh et al. (2024) likewise read STaR as an instance of EM, its greedy decoding the *E-step* specialized to a model-generated solution per problem and its rationalization a substitute for temperature sampling. Chang et al. (2025) make the loop’s guarantees more explicit in **RL-STaR**, analyzing a rationalization-free, Markov simplification of the loop through step-wise coverage parameters. Assuming at most one of the $N$ reasoning steps sits exactly at chance (zero margin, the edge of the model) and the rest are strictly better, expected return is non-decreasing across iterations.

**TRICE** (Phan et al. 2023) formalizes the loop as latent-variable EM with the rationale $z$ latent, maximizing the marginal log-likelihood $\tfrac1N\sum_i\log\sum_z p_\theta(z\mid x_i)\,p(y_i\mid z,x_i)$ under a binary verifier $p(y\mid z,x)\in\{0,1\}$. The starting observation is that STaR’s update is the gradient of the marginal likelihood $p_\theta(y\mid x)\nabla_\theta\log p_\theta(y\mid x)$, with a multiplicative $p_\theta(y\mid x)$ factor that down-weights examples the model cannot yet solve. The EM target is the log-likelihood, with gradient $\nabla_\theta\log p_\theta(y\mid x)$, and the extra $p_\theta(y\mid x)$ factor biases it. A constant would merely rescale the step, but this factor is near one on examples already solved and near zero on those unsolved. Solved examples dominate the update while unsolved ones barely move it. TRICE removes the bias in the *E-step* and controls the resulting variance in the *M-step*. The *E-step* targets the posterior $p_\theta(z\mid y,x)$, keeping a persistent per-example chain, in the manner of memoized wake-sleep (Hewitt et al. 2020). TRICE proposes candidate rationales from the model prior $p_\theta(z\mid x)$, so under the binary verifier the acceptance rule reduces to “accept iff the proposal is correct”. This is a form of hard filtering that recycles correct rationales across iterations and amortizes the cost of finding them on hard examples (warm-started from a hinted, answer-conditioned guide). The *M-step* adds a leave-one-out score-function control variate, with $p(y\mid z',x)$ the verifier correctness of trace $z'$,
$$
\hat g - b \;=\; p(y\mid z',x)\,\nabla_\theta\log p_\theta(z'\mid x) \;-\; \lambda\,\nabla_\theta\log p_\theta(\tilde z\mid x),
$$
unbiased by the score-function identity $\mathbb{E}_{p_\theta}[\nabla_\theta\log p_\theta(\tilde z\mid x)]=0$. Its variance scales as one minus the model’s per-example accuracy and vanishes as the filter-coverage diagnostic tightens. Because the chain bias is controlled across iterations, the convergence is Markovian score climbing (Naesseth et al. 2020) instead of ELBO ascent.

**Reward rAnked FineTuning** (RAFT) (Dong et al. 2023) decouples sample generation from the supervised fine-tuning step, so it applies to generative models with a reward, including language models and text-to-image diffusion. RAFT forms the target by ranking, in three steps.

1.  Data collection draws $K$ completions per prompt from the current policy at a sampling temperature that controls output diversity.

2.  Data ranking scores them with the reward and retains the highest-reward completion per prompt, a per-prompt best-of-$K$.

3.  Model fine-tuning then SFTs on the union with uniform within-set weights.

RAFT does not invoke EM directly, presenting as reward-ranked fine-tuning that separates generation from the SFT step, but the loop it alternates is the *materialize-then-project* skeleton. Data collection is the proposal that feeds the *E-step*, data ranking is the *E-step* that materializes the hard target, and model fine-tuning is the *M-step* that projects onto it. Singh et al. (2024) also cast RAFT as alternating an *E-step* and an *M-step* over mini-batches, the *E-step* taking the maximum-reward sample per context, and note that under a binary reward RAFT reduces to iterative maximum likelihood and can be seen as an instantiation of their ReST$^{\mathrm{EM}}$. Its *E-step* target is a two-stage approximation to the Boltzmann tilt, truncating support to the highest-reward sample per prompt, much as V-MPO’s filter keeps the top half of the batch, and then discarding within-set advantage by using uniform weights. Best-of-$K$ selection on its own is an inference-time procedure with no *M-step*. Dong et al. (2023) bound its expected reward above by the mean reward plus a term scaled by the reward range, and the marginal benefit of a larger sampling budget diminishes quickly. Its variance-reduced successor **GVM-RAFT** (Yao et al. 2025) reuses RAFT’s *E-step* and *M-step* (SFT) and changes the sampling allocation. It replaces static uniform per-prompt budgets with a prompt-adaptive allocation that minimizes stochastic-gradient variance under a compute budget by monitoring per-prompt acceptance rates and gradient norms.

Contemporaneous applications run the zero-temperature loop without necessarily posing a direct EM framing. The rejection-sampling fine-tuning of Llama 2 (Touvron et al. 2023) samples $K$ responses per prompt from the latest policy, keeps the one the reward model scores highest, and fine-tunes on it across successive RLHF rounds, RAFT’s per-prompt best-of-$K$ step under a learned reward. RFT (Yuan et al. 2023) applies the accept-if-correct gate once, sampling reasoning paths from a supervised model, keeping those with correct answers and distinct equation lists, and fine-tuning the pretrained model on them alongside the supervised data, with gains growing with the number of distinct paths.

**Reinforced Self-Training EM** (ReST$^{\mathrm{EM}}$) (Singh et al. 2024) is the expectation-maximization adaptation of ReST (Gulcehre et al. 2023), which had depicted a Grow and Improve alternation as growing-batch offline RL. The original ReST grows a dataset by sampling from the policy and improves on it with offline-RL losses ranked by a learned reward and raises an acceptance threshold as the policy improves. ReST$^{\mathrm{EM}}$ recasts Grow and Improve as the *E-step* and *M-step* of EM, targeting problem-solving with verifiable answers in math and code under a binary correctness reward. With a binary optimality variable $\mathcal{O}$ and $p(\mathcal{O}{=}1\mid x,y)\propto h(r(x,y))$ for a non-decreasing $h$, it maximizes the evidence lower bound of Section 3 with the *E-step* and *M-step*

$$
q_{k+1}(y\mid x)\;\propto\;\pi_k(y\mid x)\,p(\mathcal{O}{=}1\mid x,y),
  \qquad
  \theta_{k+1}\;=\;\arg\max_\theta\;\mathbb{E}_{x}\,\mathbb{E}_{y\sim q_{k+1}}\!\big[\log\pi_\theta(y\mid x)\big]. \tag{27}
$$

Generate is the *E-step* that forms $q_{k+1}$ and Improve the *M-step* SFT onto it. With $h(r)=r$ (the identity), the *M-step* is the reward-weighted log-likelihood $\theta_{k+1}=\arg\max_\theta\mathbb{E}_{y\sim\pi_k}[r(x,y)\log\pi_\theta(y\mid x)]$ and the binary correctness reward collapses the loop further as $p(\mathcal{O}{=}1\mid x,y)=\mathbf{1}[\mathrm{correct}]$ makes the *E-step* the accept-if-correct gate $\hat q\propto\pi_k\mathbf{1}[\mathrm{correct}]$ and the *M-step* plain SFT. On this binary reward, any threshold $\kappa\in(0,1)$ gives the same gate, so the rising thresholds of the original ReST have no effect and the offline-RL losses reduce to SFT. Singh et al. (2024) draw traces by temperature sampling. They drop STaR rationalization, which they found raised false positives that reach the answer through incorrect reasoning, and they fine-tune the base pretrained model afresh in each round. **REST-PG** (Salemi et al. 2025) brings ReST$^{\mathrm{EM}}$ to long-form personalized generation, where no correctness check exists. Before the loop starts, an SFT stage teaches the policy to precede responses with a reasoning path, a summary of the user’s preferences, background knowledge, and writing style distilled from their profile, such that the *E-step* proposal reasons over the personal context it must match. The accept-if-correct gate becomes an LLM judge that scores the samples against the user’s reference text. To keep easy prompts from flooding the dataset, the *E-step* filters samples above a score threshold, capped per prompt. The *M-step* weights the kept log-likelihoods by the judge’s reward. The judge scores the final response, not the reasoning path, which stays a latent trace shaped indirectly, through its effect on what the policy writes.

**Multimodal STaR** (M-STaR) (Liu et al. 2025) brings EM to multimodal reasoning. The *E-step* correctness gate and *M-step* SFT reduce to the hard-EM step as in ReST$^{\mathrm{EM}}$. It composes a RAFT-style reward rerank inside ReST$^{\mathrm{EM}}$’s correctness gate. Within the correct subset, it reranks by the minimum step-level score of a process reward model and selects the top-$K$. The iterate is propagated by cold-start from $\theta_0$ similar to the ReST$^{\mathrm{EM}}$ recipe, warm-start from $\theta_{k-1}$, or continuous self-evolving.

Lee et al. (2025) treat the rationale as the latent variable and derive a reward-filtered EM objective for learning to reason, then argue that what separates methods in this family is not the *M-step* but the *E-step* proposal. The exact *E-step* would sample the posterior $p(z\mid x,a^{\mathrm{gt}})$ over rationales that justify the known answer, which has no closed form for a language model, so the methods in this section all use some tractable surrogate for it. They instantiate three proposals, namely budgeted rejection sampling, STaR’s generate-and-filter (Section 5.2) and prompt posterior sampling, which conditions on the correct answer in the prompt as STaR’s rationalization stage does. They find prompt posterior sampling strongest on LLM-as-a-judge calibration and on summarization from feedback. That conclusion cuts against ReST$^{\mathrm{EM}}$ (Section 5.2), which dropped rationalization precisely because it raised false positives that reach the right answer through faulty reasoning, and it locates the disagreement in the choice of *E-step* proposal, not in the loop.

**EM-NeSy** (Seibt et al. 2026) runs the loop outside RL, in neuro-symbolic learning, with a network $p_\theta(z\mid x)$ that predicts latent symbols and a symbolic program that scores them against the label $a^{\mathrm{gt}}$ through $p(a^{\mathrm{gt}}\mid z)$. The *E-step* is the posterior $p_{\theta_k}(z\mid x,a^{\mathrm{gt}})\propto p_{\theta_k}(z\mid x)\,p(a^{\mathrm{gt}}\mid z)$, the accept-if-correct gate when the program is deterministic, and the *M-step* is cross-entropy to the posterior’s per-symbol marginals. Unlike the rationale posterior above, this posterior can be computed exactly, by belief propagation on tree-structured programs, and is otherwise approximated by loopy belief propagation, rejection sampling, or a MAP assignment. Under exact inference the *M-step* gradient equals the log-likelihood gradient.

#### Discussion

Zero-temperature EM has the cleanest guarantees but the coarsest signal. With a fixed binary verifier the gate is an exact posterior, but the guarantee concerns passing the check, not reasoning correctly. Pooled training spends updates on prompts the policy already solves. These two gaps, not the choice of *M-step*, limit the family.

**Filtering is all you need?** The zero-temperature loop replaces the critic and the temperature with a verifier or a reward that filters the samples, then fine-tunes the policy on the samples that pass. The filter needs only samples and a score, and the *M-step* is the usual training loss of the model, so RAFT applies the loop to language models and to text-to-image diffusion models. The gate reduces every sample to whether it passed, so the loop cannot tell a narrowly correct answer from a robust one. The samples it rejects do not go into the update.

**The guarantee is exact but narrow.** Theorem D.2 applies directly to this family, as with a fixed binary verifier the gate is the posterior under the likelihood $\mathbf{1}[\mathrm{correct}]$. Rejection sampling draws from that posterior without approximation. An *M-step* solved to the optimum then does not decrease the log-probability of a correct answer. That optimum is of the population objective $\mathbb{E}_{\hat q}[\log\pi_\theta]$. A fit to a finite accepted set maximizes the Monte Carlo estimate instead, as in Monte Carlo EM (Wei and Tanner 1990). The sampling error can make the fit lower the population objective, which we do not bound. Theorem D.15 covers stochastic gradient steps on newly accepted samples and bounds the expected gradient norm without guaranteeing ascent at every iteration. The result for the summed log-probability requires that the accepted samples of every prompt carry equal total weight. STaR’s greedy decoding and rationalization step do not sample from $\hat q$, so the guarantee covers STaR with both left out (Table 15). STaR and ReST$^{\mathrm{EM}}$ restart every *M-step* from the base model to limit overfitting. The restart is harmless at the optimum, but a finite fit from the base model must still reach the value of $\mathbb{E}_{\hat q}[\log\pi_\theta]$ at the previous iterate, which a limited training budget does not ensure. As with DAR’s standardization (Section 5.1), choices made for practical reasons remove a method from the result that would otherwise describe it. TRICE converges by Markovian score climbing instead (Section 5.2).

**The proposal should follow the task.** ReST$^{\mathrm{EM}}$ and Lee et al. (2025) reach opposite conclusions about the *E-step* proposal. ReST$^{\mathrm{EM}}$ dropped the rationalization step of STaR on math and code because it raised false positives, which are traces that reach the right answer through faulty reasoning. Lee et al. (2025) instead find that prompt posterior sampling, which conditions on the correct answer in the prompt as rationalization does, is the strongest of the proposals they compare on judge calibration and summarization from feedback. We read the difference as one of what a false positive costs. In math and code the trace is the solution being learned, so training on faulty reasoning teaches faulty reasoning. In judge calibration and summarization the rationale serves the final output, so a rationale that reaches the right output by a flawed rollout costs less. Answer-conditioned proposals therefore suit tasks where the rationale is a means to the output and should be avoided where it is the solution itself. Neither paper tests this directly.

**The guarantee is about the check, not the reasoning.** A check on the final answer cannot detect a false positive by construction, so the fixed-verifier guarantee raises the probability of passing the check. Estimating the rate of false positives means inspecting the accepted traces. An LLM judge, as in REST-PG, adds errors of its own. With a frozen judge the guarantee concerns the score of the judge. We regard this as the main limit of the theory of this family, as the quantity it guarantees and the quantity of interest differ whenever the check is incomplete.

**What diagnostics to monitor.** To see whether the loop still learns from hard prompts, track the per-prompt acceptance rate, its drift across rounds and the fraction of prompts with no accepted sample. In a pooled batch, the number of accepted samples per prompt shows which objectives the loop follows (the summed log-probability of a correct answer or the expected acceptance rate). The gate discards all rejected samples. The negative branch of PMPO is one way to use them, at the cost of a forced reference KL (Section 5.3). The accepted-only setting of PMPO reduces to the SFT step of this family.

**When to choose zero-temperature EM.** We would choose this family when a reliable check exists and a sample is either right or wrong, as in math and code with verifiable answers. We would weight prompts equally and draw the proposal from the policy. With a graded reward, the best-of-$K$ step of RAFT keeps the top sample per prompt and discards the rest of the signal. The sampled-response methods of Section 5.1, which keep the size of the reward, are the natural alternative. We would avoid the family when most prompts are rarely solved, since the gate then returns little to learn from, or when the check can pass faulty reasoning that matters downstream.

### 5.3 Non-Weighted-MLE M-step Methods

> **Figure 4.** Modifications to the Canonical Loop: Non-Weighted-MLE *M-step* Methods. $^\dagger$Boundary case (Table 4).
>
> *E-step*: Boltzmann kept, $q^\star\!\propto\!{\pi_k}\,{e^{A/\alpha}}$.
>
> *M-step*: projection replaced, $\neq$ weighted MLE.
>
> The methods (replaced projections):
>
> - **SPU**: ${\min_\theta D_{\mathrm{KL}}(\pi_\theta\,\|\,q^\star)}$ (supervised regression)
>
> - **VIREL**: ${\min_\theta D_{\mathrm{KL}}(\pi_\theta\,\|\,p_\omega)}$ ($\alpha_\omega=$ Bellman residual)
>
> - **Muesli**: ${-\mathbb{E}_{\pi}[A]+\lambda\,\mathrm{KL}(\pi_{\mathrm{CMPO}}\,\|\,\pi)}$ (clipped CMPO target)
>
> - **EXO**: ${\min_\theta D_{\mathrm{KL}}(p_{r_\theta}\,\|\,p_{r_\phi})}$ (empirical target on $K$ samples)
>
> - **$\boldsymbol{f}$-PO**: ${\mathrm{any}\ D_f}$ to $\pi^\star\!\propto\!{\pi_{\mathrm{ref}}}\,{e^{r/\alpha}}$ (preference pairs)
>
> - **PMPO**: ${\lambda\,\mathbb{E}_{\mathcal{D}_a}[\log\pi]-(1-\lambda)\,\mathbb{E}_{\mathcal{D}_r}[\log\pi]}$ ($+$ forced ref.-KL)
>
> - **SAC**: ${\min_\theta D_{\mathrm{KL}}(\pi_\theta\,\|\,e^{Q_{\mathrm{soft}}/\alpha}/Z)}$ (soft values, no $\pi_k$ factor)
>
> Boundary cases:
>
> - **MaxMin-RLHF$^\dagger$**: $q^\star\propto{\pi_{\mathrm{ref}}}\,{e^{r_{\phi_{o_{\min}}}/\alpha}}$, PPO policy step ($o_{\min}$ the worst-off subgroup)
>
> - **AWM$^\dagger$**: $q^\star\propto{\pi_{\mathrm{ref}}}\,{e^{A/\alpha}}$, GRPO M-step, ratio via flow-matching ELBO (signed group-standardized $A$, velocity-space KL)

The methods retain the scalar Boltzmann *E-step*, either explicitly or as the target implied by a reference-KL-regularized objective, but replace the weighted-MLE projection with an *M-step* that does not reduce to a detached-weight, forward-KL update. They take three forms. The first is a reverse-KL, mode-seeking projection realized by gradient optimization. The second is a general $f$-divergence projection that can recover KL. The third is a forward-KL fit augmented by a term it cannot express, a policy gradient or a negative-likelihood branch. A fourth, a clipped-ratio policy-gradient surrogate that recomputes the policy likelihood inside the update, is confined to MaxMin-RLHF and AWM, the two boundary cases that close the section (Table 4). Their update is a PPO or GRPO step, and their target is the one that the reference-KL term of their objective implies. Figure 4 maps the replaced projections onto the loop.

**Supervised policy update** (SPU) (Vuong et al. 2019) has an *E-step* that constructs the advantage-tilted Boltzmann target as MPO and V-MPO do, $q^\star(a\mid s)\propto\pi_k(a\mid s)\exp(A^{\pi_k}(s,a)/\alpha)$, with $\alpha$ the multiplier of an aggregated KL trust region in the derivation. The algorithm tunes $\alpha$ directly as a fixed hyperparameter, and it replaces the per-state clamps of the non-parametric solution with an indicator that drops from the loss the states where the current KL to $\pi_k$ exceeds a per-state budget $\varepsilon_s$. The *M-step* projects this target by the reverse KL, training the network by supervised regression

$$
\min_\theta\tfrac1N\sum_i \mathbf{1}\big[D_{\mathrm{KL}}(\pi_\theta(\cdot\mid s_i)\,\|\,\pi_k(\cdot\mid s_i))\le\varepsilon_s\big]\,D_{\mathrm{KL}}(\pi_\theta(\cdot\mid s_i)\,\|\,q^\star(\cdot\mid s_i)), \tag{28}
$$

with the indicator held as a stop-gradient mask and the epochs stopped once the batch-mean KL exceeds the aggregated budget $\varepsilon_M$.

**Soft actor-critic** (SAC) (Haarnoja, Zhou, Abbeel, et al. 2018) is the off-policy actor-critic of the maximum-entropy branch of control as inference (Section 3). It approximates *soft policy iteration*, which Haarnoja, Zhou, Abbeel, et al. (2018) derive in the tabular setting (their Section 4.1). Soft policy iteration alternates soft policy evaluation with an improvement step that builds the Boltzmann distribution of the soft action value of the current policy at every state and projects it onto a policy class $\Pi$ by the reverse KL, the information projection,
$$
\pi_{k+1}(\cdot\mid s)\;=\;\arg\min_{\pi\in\Pi}\;D_{\mathrm{KL}}\!\Big(\pi(\cdot\mid s)\,\Big\|\,\frac{\exp\!\big(Q^{\pi_k}_{\mathrm{soft}}(s,\cdot)/\alpha\big)}{Z(s)}\Big).
$$
The authors describe this step as a projection of the improved policy onto $\Pi$, so the loop materializes a target and projects onto it in their own terms. SAC does not run either step to convergence. It alternates stochastic-gradient steps on a learned soft critic and on the policy, and fits the policy by the KL above averaged over states from a replay buffer, minimized through a reparameterized policy. The soft value $Q_{\mathrm{soft}}$ adds the entropy of the policy at later states, scaled by $\alpha$, to the return. Haarnoja, Zhou, Abbeel, et al. (2018) absorb $\alpha$ into the reward by scaling it by $1/\alpha$, and Haarnoja, Zhou, Hartikainen, et al. (2018) keep it explicit, fixed or adjusted by a dual toward a target entropy. The target carries no factor of $\pi_k$. These are the three choices of Section 3 in which SAC departs from the canonical loop, with a fixed prior as anchor, soft values, and the reverse KL. This divergence needs samples of the policy and the value of the critic, not samples of the target, which makes it practical for continuous actions. For soft policy iteration with exact soft values and finitely many actions, Haarnoja, Zhou, Abbeel, et al. (2018) prove that the projected policy does not decrease the soft action value (their Lemma 2), a guarantee about the entropy-regularized return, not the return itself. The one property of the projection that the proof uses is that $\pi_k\in\Pi$ is a feasible choice, so the result holds for any $\pi_{k+1}\in\Pi$ whose KL to the target is no larger than that of $\pi_k$ at every state. SAC does not inherit the guarantee, because a few gradient steps on the state-averaged KL, against a learned critic, can increase the KL at some states.

The **variational inference framework for RL** (VIREL) of (Fellows et al. 2019) makes the critic the model on which inference is run

$$
p_\omega(a\mid s) \;\propto\; \underbrace{\exp\!\big(\hat Q_\omega(s,a)/\alpha_\omega\big)}_{\text{Boltzmann}}, \qquad \alpha_\omega \;\propto\; \underbrace{\big\lVert \mathcal{T}^{\pi_\omega}\hat Q_\omega - \hat Q_\omega\big\rVert_2^2}_{\text{Bellman residual}}. \tag{29}
$$

The learned model parameters are the critic’s $\omega$, and the temperature is the critic’s own error. The Boltzmann target sets the temperature to the scaled squared $L_2$ Bellman residual, with $\mathcal{T}^{\pi_\omega}$ the Bellman operator under the Boltzmann policy $\pi_\omega\coloneqq p_\omega$, a self-referential definition that makes the temperature a functional of the critic instead of a constant to tune. While the critic is inaccurate, the large residual flattens the exponent and the target is nearly uniform over actions. As $\hat Q_\omega\to Q^\star$ and $\alpha_\omega\to0$, the vanishing temperature amplifies the value differences and the target collapses onto the greedy action, so exploration anneals with the critic’s own progress and a deterministic optimal policy is recovered in the limit. The actor update is the mode-seeking reverse-KL projection $\min_\theta D_{\mathrm{KL}}(\pi_\theta\,\|\,p_\omega)$, realized by entropy-regularized policy gradient and scaled by $\alpha_\omega$ to cancel the $1/\alpha_\omega$ ill-conditioning near convergence. VIREL labels the steps in the variational-inference tradition, where the *E-step* optimizes the variational distribution (here the actor $\pi_\theta$) and the *M-step* the model parameters (here the critic $\omega$), the reverse of our convention. VIREL’s *E-step* is our *M-step*, and VIREL’s *M-step* is the policy-evaluation step that supplies our *E-step*. They recover MPO (Section 4) by adding to the ELBO a parametric prior $p_{\theta'}(s,a)=\mathcal{U}(s)\,\pi_{\theta'}(a\mid s)$, uniform over states with a learned action prior, and specifying a hyper-prior $p(\omega)$, which yields the MPO objective with the strength of the KL regularization set adaptively by $\alpha_\omega$.

**Muesli** (Hessel et al. 2021) designs a policy update meant to satisfy a list of desiderata that is not met by policy gradients or by regularized policy optimization. Policy gradients estimate the update from samples which enables them to scale to the large and continuous action spaces a search cannot enumerate. They stay sensitive to reward and advantage scale and to off-policy data, the robustness that regularized policy optimization supplies. MPO (Section 4) achieves that robustness through constrained optimization at the cost of a dual temperature solved every step, and MuZero (Schrittwieser et al. 2020) through a per-step tree search. Muesli avoids both, estimating the regularized target by sampling, distilling it into the policy network by a forward KL, and acting from the network directly. The *E-step* clips the normalized advantage exponent
$$
\pi_{\mathrm{CMPO}}(a\mid s)\propto\pi_{\mathrm{prior}}(a\mid s)\,\exp(\mathrm{clip}(A(s,a),-\varepsilon_{\mathrm{clip}},\varepsilon_{\mathrm{clip}})).
$$
Here $\pi_{\mathrm{prior}}$ is Muesli’s anchor, the previous policy, which the paper allows to be an arbitrary earlier iterate so that stale data can be reused. The clip bounds this target’s total-variation distance to the prior. The worst case of this distance over priors, advantages, and states is given exactly by
$$
\max_{\pi_{\mathrm{prior}},\,A,\,s}\ D_{\mathrm{TV}}\!\big(\pi_{\mathrm{CMPO}}(\cdot\mid s),\,\pi_{\mathrm{prior}}(\cdot\mid s)\big)=\tanh\!\left(\frac{\varepsilon_{\mathrm{clip}}}{2}\right),
$$
with $D_{\mathrm{TV}}(\pi',\pi)=\tfrac12\sum_a|\pi'(a\mid s)-\pi(a\mid s)|$ the total-variation distance, an $f$-divergence (Csiszár 1963) with generator $f(u)=\tfrac12|u-1|$. This makes the update robust to large advantage magnitudes while preserving full support. The *M-step* combines the forward-KL distillation of this target with a policy-gradient term,

$$
\mathcal{L}_{\mathrm{PG+CMPO}}=-\mathbb{E}_{a\sim\pi}[A(s,a)] + \lambda\,\mathrm{KL}(\pi_{\mathrm{CMPO}}\,\|\,\pi). \tag{30}
$$

The advantage uses a one-step model look-ahead minus a state-value baseline, standardized by a running estimate of its standard deviation, and value learning unrolls the model further with Retrace returns.

**Efficient Exact Optimization** (EXO) (Ji et al. 2024) optimizes the alignment objective, maximizing reward at minimal deviation from the reference. RL minimizes this KL through high-variance, inefficient updates, while DPO minimizes the forward mass-covering KL instead, settling for a solution that spreads probability across all the target’s modes without concentrating on the optimal ones. EXO optimizes in the mode-seeking direction, provably and for arbitrary policy parameterization. The *E-step* instantiates the empirical Boltzmann target over the $K$ sampled responses per prompt, anchored to a fixed SFT reference

$$
p_{r_\phi}(i\mid y_{1:K}, x) \;=\; \frac{\exp(r_\phi(x, y_i)/\alpha)}{\sum_j \exp(r_\phi(x, y_j)/\alpha)}. \tag{31}
$$

The *M-step* matches to it the softmax $p_{r_\theta}$ over the policy’s implicit reward $r_\theta$, its log-ratio to the reference, by minimizing the reverse mode-seeking KL on the simplex, $\mathcal{L}_{\mathrm{EXO}}=\mathbb{E}[D_{\mathrm{KL}}(p_{r_\theta}\,\|\,p_{r_\phi})]$.

**$f$-PO** (Han et al. 2025) maintains EXO’s *E-step* tilted target and turns the projection direction into a free parameter. This generalizes the *M-step* from a KL to an arbitrary $f$-divergence between the policy and the optimal tilted policy $\pi^\star\propto\pi_{\mathrm{ref}}\exp(r/\alpha)$. Writing the implicit reward as the log-ratio $r_\theta(x,y)=\alpha\big(\log\pi_\theta(y\mid x)-\log\pi_{\mathrm{ref}}(y\mid x)\big)$, it projects onto that target over offline preference pairs, a preferred $y^+$ and a dis-preferred $y^-$, through the convex generator $f$, with $\ell$ a label-smoothing parameter that softens the pairwise target

$$
\mathcal{L}_{f\text{-PO}} \;=\; \mathbb{E}_{(x,y^+,y^-)\sim\mathcal{D}}\Big[\underbrace{(1-\ell)\,f\!\Big(\tfrac{\sigma(r_\theta(x,y^+)-r_\theta(x,y^-))}{1-\ell}\Big)}_{\text{preferred pair}} \;+\; \underbrace{\ell\,f\!\Big(\tfrac{\sigma(r_\theta(x,y^-)-r_\theta(x,y^+))}{\ell}\Big)}_{\text{smoothing}}\Big]. \tag{32}
$$

Preference optimization usually learns from the contrast between paired data, a preferred and a dis-preferred response to the prompt. **Preference-based MPO** (PMPO) (Abdolmaleki et al. 2025) removes that requirement, enabling settings where the two pools are unpaired, of unequal size, or where just one side is available. It learns from an arbitrary number of unpaired preferred or dis-preferred outcomes. PMPO comes from the MPO probabilistic-inference view (Section 4) and applies it to preference optimization, staying domain-general across continuous control and LLM alignment. The exponential tilt we have seen is a positive reweighting of sampled outcomes. The probability of a bad outcome can still fall, because normalization moves mass toward outcomes with larger weights, but a bad sample is not used as negative feedback. PMPO adds a second, negative branch, derived from the variational reparameterization, that explicitly drives dis-preferred outcomes down. With a binary success variable $S$ and a reference policy, the *E-step* sets $q^\star(y\mid x)\propto\pi_{\mathrm{ref}}(y\mid x)\,p(S\mid y,x)$. Re-expressing $q^\star$ through the complementary event gives a dis-preferred branch, and its Monte-Carlo estimate over rejected samples is

$$
\mathcal{J}_r(\pi_\theta;x) \;=\; \underbrace{-\,\mathbb{E}_{y\sim\mathcal{D}_r}\!\big[\log\pi_\theta(y\mid x)\big]}_{\text{lower rejected}} \;-\; \underbrace{\beta\,D_{\mathrm{KL}}\!\big(\pi_{\mathrm{ref}}\,\|\,\pi_\theta\big)}_{\text{forced anchor}}, \tag{33}
$$

where the KL term is algebraically forced by the variational reparameterization, without which the negative term admits arbitrary out-of-data solutions. Abdolmaleki et al. (2025) report that a sufficiently large $\beta$ stabilizes it, and that the more the update leans on negative feedback the larger $\beta$ must be. Combining the branches with a mixing weight $\lambda$ gives the practical *M-step* objective

$$
\mathcal{J}_{ar}(\pi_\theta;x) \;=\; \underbrace{\lambda\,\mathbb{E}_{y\sim\mathcal{D}_a}\!\big[\log\pi_\theta(y\mid x)\big]}_{\text{raise accepted}} \;-\; \underbrace{(1-\lambda)\,\mathbb{E}_{y\sim\mathcal{D}_r}\!\big[\log\pi_\theta(y\mid x)\big]}_{\text{lower rejected}}
  \;-\; \underbrace{\beta\,\mathbf{1}[\lambda<1]\,D_{\mathrm{KL}}\!\big(\pi_{\mathrm{ref}}\,\|\,\pi_\theta\big)}_{\text{anchor (forced when }\lambda<1)}. \tag{34}
$$

Accepted-only (PMPO-A, $\lambda=1$) removes the negative branch, and with it the KL that the reparameterization ties to that branch. Since accepted-only PMPO is insensitive to $\beta$, the objective reduces to plain SFT on $\mathcal{D}_a$, coinciding in our framing with ReST$^{\mathrm{EM}}$ (Section 5.2) at a fixed reference. The other two are rejected-only (PMPO-R, $\lambda=0$) and balanced (PMPO-AR, $\lambda=1/2$). Because $\mathcal{D}_a$ and $\mathcal{D}_r$ enter as independent pools, the accepted-only and rejected-only regimes are the one-sided cases where all feedback is positive or all is negative. PMPO runs with either a frozen reference for offline alignment or one refreshed at $N$-step intervals for iterative control. It is also the policy objective of Dreamer 4 (Hafner et al. 2025), which splits imagined states by the sign of the $\lambda$-return advantage and swaps the prior-KL direction to $D_{\mathrm{KL}}(\pi_\theta\,\|\,\pi_{\mathrm{prior}})$.

**MaxMin-RLHF** (Chakraborty et al. 2024) shows through an impossibility bound that the single-reward alignment gap is lower-bounded proportionally to population diversity. This motivates a mixture of subgroup reward models learned by EM with the user subgroup as latent. The *E-step* hard-assigns each user to the subgroup with the Bradley–Terry likelihood that best explains the preferences of that user, and the *M-step* re-estimates the rewards by Bradley–Terry cross-entropy. The policy stage pursues an egalitarian max-min objective $\max_\pi\min_{o}\{J_{r_{\phi_o}}(\pi)-\alpha\,\mathbb{E}_x[D_{\mathrm{KL}}(\pi\|\pi_{\mathrm{ref}})]\}$, with $J_{r}(\pi)$ the expected return under reward $r$. Every round selects the current worst-off subgroup $o_{\min}=\arg\min_o J_{r_{\phi_o}}(\pi_k)$ and takes the RL fine-tuning step of standard RLHF on its KL-regularized return, a PPO update in their algorithm. This objective implies the fixed-anchor target $q^\star\propto\pi_{\mathrm{ref}}\exp(r_{\phi_{o_{\min}}}/\alpha)$, the closed form that the authors use in their impossibility proof, but the update does not fit it. We discuss MaxMin-RLHF as a boundary case rather than a member, since the policy stage is that of PPO-based RLHF. We include it for the reward-learning stage, an EM over latent user subgroups that produces the subgroup rewards from which every round picks the worst-off one (Table 4).

**Advantage Weighted Matching** (AWM), by Xue et al. (2026), brings the clipped-ratio form to large-scale text-to-image diffusion and flow matching models. Despite its name, AWM is not the matching-loss *M-step* discussed in Section 5.4. It optimizes a GRPO objective $\mathbb{E}\big[\tfrac{\pi_\theta}{\pi_{\theta_{\mathrm{old}}}}A_i\big]-\alpha\,D_{\mathrm{KL}}(\pi_\theta\Vert\pi_{\mathrm{ref}})$, with the KL coefficient $\alpha$ ($\beta$ in their notation), where $A_i$ is the signed standardized group-relative advantage, and the likelihood ratio is estimated through the flow-matching ELBO as $\exp\!\big(-(\ell_\theta-\ell_{\theta_{\mathrm{old}}})\big)$, with $\ell_\theta$ the flow-matching loss on the sampled image. As with MaxMin-RLHF, the reference KL implicitly targets $q^\star\propto\pi_{\mathrm{ref}}\exp(A/\alpha)$. On-policy, the gradient reduces to the advantage-weighted flow-matching gradient $-A_i\nabla_\theta\ell_\theta$, but the weight is signed and the likelihood ratio is recomputed inside the update, so the update is not a detached-weight regression onto a fixed target. AWM is therefore also a boundary case. We include it because its on-policy gradient is the weighted matching gradient of Section 5.4, which links the clipped-ratio updates of this section to the matching losses of generative policies.

#### Discussion

The methods in this family depart from the weighted-MLE projection on explicitly stated grounds. Most forfeit the guarantee in doing so. In place of a bound they rely on safeguards, such as clip bands, masks and forced KL terms, of the kind policy gradients already use. For the boundary cases, whose update is a policy-gradient step, the EM view exposes the target that the update approaches without adding a guarantee or introducing changes to the algorithm.

**Sacrifices made by replacement.** This family replaces the detached-weight forward-KL fit with four kinds of *M-step*, adopted for different reasons that all come with a cost. SPU, SAC and EXO fit by the reverse KL. SAC adopts it because it needs samples of the policy, not of the target. EXO argues that the mode-seeking direction concentrates the policy on the optimal modes of the target, where the forward KL spreads it across all of them. That concentration is the intended effect, with a loss of diversity as the expected cost. $f$-PO makes the direction a free parameter, which leaves the choice to the user. Like Muesli, MaxMin-RLHF and AWM keep the on-policy likelihood-ratio signal that a detached weight discards. They inherit the clip band that ratio methods need. PMPO uses rejected samples as explicit negative feedback, pushing their probability down directly, where a positive weight lowers a probability indirectly, through normalization. Its authors report, however, that the forced reference KL must grow as the update leans on negative feedback, so the negative branch does not stand on its own. VIREL ties the temperature to the Bellman residual of the critic, which anneals the target with the progress of the critic by design.

**The guarantee follows the target, not the direction of the divergence.** Replacing the projection costs most of these methods their guarantee on the return. Proposition D.18 still covers SPU, with the iterate as anchor, and Muesli, with the prior as anchor. The bound of Qu et al. (2026) covers the reverse-KL form of LPO on $\Delta^{K-1}$. For SAC, VIREL, EXO, $f$-PO, PMPO, MaxMin-RLHF and AWM, Appendix D gives no guarantee on the return (Remark D.12). The guarantee of soft policy iteration, which SAC approximates, concerns the entropy-regularized return. The KL direction does not decide this, as SPU fits by the reverse KL yet stays covered. The bound of Wang et al. (2018) covers reverse-KL fits, as does the guarantee of soft policy iteration. The seven methods lose the guarantee through their targets or their updates. The targets of SAC and VIREL are not anchored on the current policy, while EXO and $f$-PO define their targets on the sampled responses. The negative branch of PMPO and the clipped-ratio steps of MaxMin-RLHF and AWM fit no target. A method that wants to keep the guarantee should change the direction of the fit while leaving the target and anchor alone, as SPU does. The direction does not decide how much the guarantee delivers either, since the distance from the fitted policy to its target enters Proposition D.18 as a penalty whichever divergence the fit minimizes.

**Safeguards approximate the guarantee.** In place of a guarantee, the methods rely on their own safeguards, which bound different things. Muesli clips the exponent of the target, which bounds the target itself, by $\tanh(\varepsilon_{\mathrm{clip}}/2)$ in total variation from the prior. SPU’s per-state KL mask and early stopping enforce KL budgets on the update. The clip band of MaxMin-RLHF and AWM removes the incentive to move the ratio past the band on the sampled responses, which does not bound the target or the divergence. PMPO relies on the forced reference KL, whose weight must be raised as the update leans on negative feedback.

**Some are policy gradients with an EM motivation.** Several of these methods implement the projection with a policy gradient, VIREL through an entropy-regularized policy gradient, MaxMin-RLHF and AWM through PPO and GRPO steps, and Muesli through an added policy-gradient term. For MaxMin-RLHF and AWM these steps are the whole update. Casting it as EM identifies the target that the reference KL implies without changing the algorithm or adding a guarantee. This also holds for PPO-based RLHF, so it is not what admits them. We discuss them as boundary cases for the steps they add, the EM over user subgroups of MaxMin-RLHF and the matching gradient of AWM (Table 4). We would not expect results about the EM loop to transfer to them. Muesli and VIREL sit in between, with a distillation or a reverse-KL fit beside the policy-gradient term. Section 7 traces where the two families coincide and where they separate.

**What diagnostics to monitor.** A mode-seeking fit concentrates the policy on the modes of the target by design, so tracking policy entropy or response diversity alongside the return shows how much diversity the fit gives up. For the clipped-ratio methods, the fraction of samples with a ratio outside the clip band shows how far the policy has moved from the policy that generated the samples. For PMPO, the KL to the reference shows whether $\beta$ is large enough for the share of negative feedback.

**When to choose a non-weighted-MLE *M-step*.** We would choose a reverse-KL fit when a single good mode is worth the loss of diversity, as in alignment toward one preferred behavior. We would use SPU when that fit must keep the guarantee. SAC suits continuous control when the entropy-regularized return is an acceptable objective, since the reverse-KL fit needs no samples of the target. PMPO is the choice when feedback is unpaired or one-sided, with the KL weight raised as the share of negative feedback grows. MaxMin-RLHF is appropriate for a population with conflicting preferences, as the max-min objective protects the worst-off subgroup. If the update is going to be a PPO or GRPO step anyway, we see little gained from EM beyond a description of the target. We would avoid this family when the diversity of the output matters, or when a guarantee on the return is required outside SPU and Muesli.

### 5.4 Matching Losses as M-steps for Generative Policies

> **Figure 5.** Modifications to the Canonical Loop: Matching Losses as M-steps for Generative Policies. The diagram shows the canonical target of Figure 1 for reference, and every row gives the weight of one method.
>
> *E-step*: Boltzmann kept, $q^\star\!\propto\!{\pi_k}\,{e^{A/\alpha}}$.
>
> *M-step*: projection replaced, by ${w_k}\,{\mathcal{L}_{\mathrm{match}}}$.
>
> The methods (weighted matching losses):
>
> - **QVPO**: ${\max(A,0)}\,{\mathcal{L}_{\mathrm{SM}}}$ (linear; $+$ uniform-action entropy)
>
> - **DRWR**: ${e^{R/\alpha}}\,{\mathcal{L}_{\mathrm{SM}}}$ (exponentiated return, as RWR)
>
> - **DAWR**: ${e^{A/\alpha}}\,{\mathcal{L}_{\mathrm{SM}}}$ (baselined advantage, as AWR)
>
> - **GMPO**: $\tfrac{1}{Z(s)}{e^{(Q-V)/\alpha}}\,{\mathcal{L}_{\mathrm{match}}}$ (score and flow instantiations)
>
> - **EFM/QIPO**: ${e^{-\mathcal{E}/\alpha}}\,{\mathcal{L}_{\mathrm{FM}}}$, $\mathcal{E}=-Q$ (exact at the optimum)

Recent advances in generative models have promoted interest in their use as highly expressive policies. One of the biggest challenges in training them is that, when parameterizing $\pi_{\theta}$ as a diffusion (Sohl-Dickstein et al. 2015; Ho et al. 2020) or flow matching (Lipman et al. 2023) model, the evaluation of $\log\pi_\theta(a\mid s)$ is generally prohibitive. While many alternatives have surged to tackle this challenge, in this work we focus on a class of methods that fits in the EM mold. These methods keep the Boltzmann *E-step* but replace the exact weighted-MLE projection with a weighted *matching loss*. To keep the focus of this section on RL and presenting the methods within the EM framework, we refer the reader to the excellent resources by Lai et al. (2025) and Lipman et al. (2024) for further background in flow-based generative modeling.

Specifically, a diffusion policy (Chi et al. 2023) represents $\pi_\theta(a\mid s)$ as the marginal of a reverse denoising process, where the action may vary from robotic control (Ren et al. 2025) to a generated image (Black et al. 2024). Starting from Gaussian noise $a^{(N)}\sim\mathcal{N}(0,I)$, the policy iteratively denoises through learned transitions $p_\theta(a^{(n-1)}\mid a^{(n)}, s)$ for $n=N,\dots,1$, producing a clean action $a^{(0)}$ that the environment receives. The parenthesized superscript $(n)$ indexes the denoising step of the policy’s internal generation process, distinct from the MDP time step $t$. With this formulation, $\log\pi_\theta(a\mid s)$ may be characterized by the following ELBO

$$
-\log\pi_\theta(a^{(0)}\mid s)
  \;\leq\;
  \mathcal{L}_{\mathrm{ELBO}}(\theta;\, a^{(0)}, s)
  = \sum_{n=1}^{N}\lambda(n)\,
  \mathbb{E}_{\xi\sim\mathcal{N}(0,I)}\!\Big[
    \big\lVert \xi - \xi_\theta(\sqrt{1-\sigma_n^2}\,a^{(0)} + \sigma_n\xi,\, n,\, s)\big\rVert^2
  \Big] + C, \tag{35}
$$

where $\xi_\theta$ is the noise-prediction network, $\sigma_n$ is the noise level of the variance-preserving forward process, with signal scale $\sqrt{1-\sigma_n^2}$, and the $\lambda(n)$ are ELBO-derived denoising-step weights (Ho et al. 2020). The standard score-matching training loss

$$
\mathcal{L}_{\mathrm{SM}}(\theta;\, a^{(0)}, s)
  = \mathbb{E}_{n\sim\mathcal{U}\{1,\dots,N\},\;\xi\sim\mathcal{N}(0,I)}\!\Big[
    \big\lVert \xi - \xi_\theta(\sqrt{1-\sigma_n^2}\,a^{(0)} + \sigma_n\xi,\, n,\, s)\big\rVert^2
  \Big] \tag{36}
$$

is a reweighting of Equation (35), uniform over denoising steps, that serves as a practical surrogate for $-\log\pi_\theta$.

Similarly, flow matching policies (Park et al. 2025) learn a velocity field $v_{\theta}$, which when integrated against a probability flow ODE, produces an action sample. The corresponding loss function is given by

$$
\mathcal{L}_{\mathrm{FM}}(\theta;\, a^{(0)}, s)
  = \mathbb{E}_{n\sim\mathcal{U}(0,1),\;\xi\sim\mathcal{N}(0,I)}\!\Big[
    \big\lVert (a^{(0)} - \xi) - v_\theta\!\big((1-n)\xi + n\,a^{(0)},\, n,\, s\big)\big\rVert^2
  \Big]. \tag{37}
$$

Given these losses, the canonical forward-KL *M-step* $\min_\theta D_{\mathrm{KL}}(q^\star\Vert\pi_\theta) = -\mathbb{E}_{q^\star}[\log\pi_\theta] + \mathrm{const}$ is then replaced by a surrogate,

$$
\theta_{k+1}
  = \arg\min_\theta\;
  \mathbb{E}_{s\sim d^{\pi_k},\, a^{(0)}\sim\pi_k(\cdot\mid s)}\!\Big[
    w_k(s, a^{(0)})\;\mathcal{L}_{\mathrm{match}}(\theta;\, a^{(0)}, s)
  \Big], \tag{38}
$$

where

$$
w_k(s, a^{(0)}) = \exp\!\Big(\frac{A^{\pi_k}(s, a^{(0)})}{\alpha}\Big) \tag{39}
$$

is the Boltzmann weight from the *E-step*, formed at $\pi_k$ and detached from $\theta$. The weight is formed at $\pi_k$, the policy appears in the training loss and nowhere else, and the *M-step* is a regression onto a fixed target. Since $-\log\pi_\theta\le\mathcal{L}_{\mathrm{ELBO}}$ and $w_k\ge0$, taking $\mathcal{L}_{\mathrm{match}}=\mathcal{L}_{\mathrm{ELBO}}$ turns Equation (38) into an upper bound on the forward KL $D_{\mathrm{KL}}(q^\star\Vert\pi_\theta)$, weighted per state by $Z_k(s)=\mathbb{E}_{\pi_k}[w_k]$ up to a constant in $\theta$, so every *M-step* decreases this bound. This does not apply directly to Equation (36), which is not in general an upper bound on $-\log\pi_\theta$. In particular, Song et al. (2021) show that a weighted combination of score-matching losses bounds the KL under a specific weighting of the denoising steps, which the uniform weighting of Equation (36) does not match in general. With $\mathcal{L}_{\mathrm{SM}}$, the *M-step* therefore minimizes a surrogate, not a bound. Nevertheless, since $w_k$ is detached, the objective in every state is simply the matching loss under $q^\star$ scaled by $Z_k(s)$. With sufficient capacity, the minimizer is therefore the score or velocity field of $q^\star$ at every noise level, whatever the per-step weighting. Figure 5 maps the weighted losses onto the loop.

As a representative of this class of methods, Ding et al. (2024) present **Q-weighted Variational Policy Optimization** (QVPO), deriving a Q-weighted variational loss that, when $Q\ge0$, provides a tight lower bound on the policy objective for diffusion policies in online RL. Unlike other methods in this family, QVPO does not use the Boltzmann weight in Equation (39). Arguing that the exponential weights used by AWR and EDP are too conservative for online RL, Ding et al. (2024) make the *E-step* weight in QVPO *linear* in $Q$, and the corresponding one-step target is $p(a\mid s)\propto\pi_k(a\mid s)\,Q(s,a)$ on $\{Q>0\}$. To handle negative values, the weight is passed through either a floored-$Q$ transform (*qcut*) or the advantage transform $w(s,a)=\max\big(Q(s,a)-\bar V(s),\,0\big)$ (*qadv*), where $\bar V(s)$ is the mean $Q$ over samples from the current policy. The weight is still detached and multiplies the *M-step* score-matching loss, so the update keeps the detached-weight matching-loss form in Equation (38) with a non-Boltzmann $w_k$ (cf. Table 5). QVPO adds an entropy regularization term in the form of a denoising loss on uniformly sampled actions, with the goal of encouraging exploration. This targets a failure mode they observe for diffusion policies, where exploration diminishes as the number of diffusion steps is reduced. QVPO uses an efficient behavior policy that samples several actions from the diffusion policy, then uses the one with the highest $Q$, which reduces the diffusion policy’s variance and improves sample efficiency during online interaction.

Ren et al. (2025) introduce **DRWR** and **DAWR**. They are the most direct instantiation of the *materialize-then-project* loop with a matching-loss *M-step*. Ren et al. (2025) introduce these methods as baselines for their own Diffusion Policy Policy Optimization (DPPO) method, but DPPO does *not* fit the EM framework. DPPO sidesteps the intractable marginal likelihood by embedding the denoising chain into the environment MDP as a two-layer MDP, in which the denoising steps are actions with explicit Gaussian likelihoods, and applies PPO to this MDP. The update is a clipped-ratio policy gradient on these per-step likelihoods. It does not materialize a target distribution to fit, so there is no E-step, and the update is a gradient step on the return. DRWR weights the score-matching loss by the exponentiated return, analogous to RWR (Section 4).

$$
\mathcal{L}_{\mathrm{DRWR}}(\theta)
  = \mathbb{E}_{s,\, a^{(0)}\sim\pi_k}\!\Big[
    \exp\!\big(R(s, a^{(0)})/\alpha\big)\;\mathcal{L}_{\mathrm{SM}}(\theta;\, a^{(0)}, s)
  \Big], \tag{40}
$$

and DAWR replaces the return with an advantage to a learned value baseline, similar to AWR (Section 4). The temperature $\alpha$ is fixed. The *E-step* is the standard Boltzmann tilt over trajectory-level outcomes, not over individual denoising steps.

Contemporary to DRWR and DAWR, Zhang et al. (2024) derived the advantage-weighted matching objective from the KL-regularized RL objective for **Generative Model Policy Optimization** (GMPO). Starting from the *E-step* Boltzmann target $q^\star(a\mid s) \propto \mu(a\mid s)\exp((Q(s,a)-V(s))/\alpha)$, the forward-KL *M-step* projection onto a generative policy yields

$$
\mathcal{L}_{\mathrm{GMPO}}(\theta) = \mathbb{E}_{(s,a)\sim\mathcal{D}_\mu}\left[ \frac{\exp\left((Q(s,a)-V(s))/\alpha\right)}{Z(s)}
    \;\mathcal{L}_{\mathrm{match}}(\theta; a, s)
  \right], \tag{41}
$$

the matching loss weighted by the normalized exponentiated advantage, with $Q$ and $V$ estimated by a learned critic. GMPO explicitly treats diffusion and flow matching as interchangeable policy classes within one algorithm, providing score-matching and flow-matching instantiations of the same objective. The companion method GMPG provides an offline reverse-KL policy-gradient counterpart.

With **Energy-weighted Flow Matching** (EFM), Zhang et al. (2025) confirm the exactness of the matching-loss *M-step*. For an *E-step* target $q(a) \propto p(a)\exp(-\mathcal{E}(a)/\alpha)$, where $\mathcal{E} = -Q$, EFM proves that, given enough model capacity and data, the minimizer of the energy-weighted conditional flow matching loss is *exactly* the velocity field that generates $q$, so the *M-step* does not need to be justified through the ELBO bound in Equation (35). The resulting algorithm, **Q-weighted Iterative Policy Optimization** (QIPO), fits a Q-function and then repeatedly runs the energy-weighted *M-step*, regenerating the support actions from the current policy. The learned velocity field then samples from the Boltzmann-tilted distribution directly, without auxiliary guidance models. The guarantee concerns the optimum of the loss under a fixed energy and sufficient model capacity, so it does not cover a learned $Q$ or a regression solved approximately. The optimum argument also applies to the normalized weighted loss in GMPO (Equation (41)), which Zhang et al. (2024) derive as the matching loss evaluated under $q^\star$. EFM’s main contribution is therefore to state and prove this property for flow-matching policies and to build an iterative algorithm on it. It does not provide a guarantee that the other methods lack in principle.

EFM is not the first exactness result for Boltzmann-tilted generative policies. **Contrastive Energy Prediction** (CEP), with its algorithm **Q-guided Policy Optimization** (QGPO) by Lu et al. (2023), targets the same $q \propto \mu\exp(Q/\alpha)$ in offline RL, but does so at sampling time, not in the *M-step*. A behavior diffusion model is pretrained and kept fixed, a Q-function is learned, and a separate time-dependent energy network $\mathcal{E}_\psi(a^{(n)}, n, s)$ is trained with a contrastive (softmax over sampled actions) objective. Lu et al. (2023) prove that, given unlimited model capacity and data, the gradient of its optimum equals that of the exact intermediate energy $\mathcal{E}_n(a^{(n)}) = -\log\mathbb{E}_{\mu(a^{(0)}\mid a^{(n)},s)}\big[\exp(Q(s,a^{(0)})/\alpha)\big]$, so adding $-\nabla_{a^{(n)}}\mathcal{E}_n$ to the behavior score yields exact guided sampling from $q$. In practice, QGPO multiplies this guidance by a tuned scale larger than one, which no longer samples from $q$ exactly, as Zhang et al. (2025) point out. The main theoretical difference is that CEP studies an additive guidance term on top of a frozen behavior model, whereas EFM focuses on the policy’s own velocity field. In the EM view, EFM is an *M-step* in the strict sense and QGPO is not, since QGPO does not project $\pi_\theta$ onto $q$. Placing the exact target inside the *M-step* is what removes the auxiliary energy network and its gradient evaluations at sampling time, and it makes iterating the tilt, as QIPO does, a matter of retraining the policy.

#### Discussion

The matching-loss *M-step* brings diffusion and flow-matching policies into the loop at a trade-off from the loop’s guarantees. The results in this family hold at the population optimum of a surrogate loss. The improvement bound in Proposition D.18 depends on the fitted policy through its total-variation distance to the target. For diffusion policies, convergence results bound that distance by the excess score-matching loss, under method-specific assumptions. For flow-matching policies, the available results bound a Wasserstein distance instead, which enters the bound through a critic that is Lipschitz in the action (Appendix D.5). How useful the bound is then depends on how well the regression is solved and on how the loss weights the noise levels.

**Trade-off on the surrogate loss.** These methods keep the detached weight, so the *M-step* is still a weighted regression, now of a score or a velocity field. All but QVPO keep the Boltzmann *E-step*. Keeping the regression lets diffusion and flow-matching policies into the loop without a tractable likelihood. However, the maximum-likelihood guarantees are now dependent on how closely the policy matches the target, which in turn depends on which matching loss is used and how well the regression problem is solved with it. With $\mathcal{L}_{\mathrm{ELBO}}$, the weighted loss bounds the forward KL to the target from above, up to a per-state weight and a constant. DRWR, DAWR and QVPO use the uniformly weighted $\mathcal{L}_{\mathrm{SM}}$, which is not itself a bound on the likelihood, but its excess over the minimum still controls the fit. At every noise level, the excess loss is the score error scaled by the noise variance. Chen et al. (2023) and Benton, Bortoli, et al. (2024) bound the total-variation distance between the sampled policy and the target by the score error plus discretization terms, Benton, Bortoli, et al. (2024) through the KL divergence to the target smoothed by early stopping. In other words, the uniform weighting still bounds the fit, but up to a factor that grows at the smallest noise levels. For flow matching, Benton, Deligiannidis, et al. (2024) show a bound for the Wasserstein distance to the target by the uniform loss that is exponential in the Lipschitz constant of the learned velocity field. A small Wasserstein distance does not imply a small total-variation distance, so this result does not bound the error term of Proposition D.18 as stated. Using the Wasserstein bound requires the critic to be $L_s$-Lipschitz in the action at every state $s$, in which case $L_s\,W_2$ replaces the total-variation penalty (Appendix D.5). EFM proves that, with enough capacity and data, the minimizer of the loss is the velocity field that generates $q$. An analogous argument holds for the normalized loss of GMPO. Both results hold at the population optimum for a fixed energy but need not hold for a learned $Q$ or an approximate regression. We would use the ELBO weighting wherever fidelity to the target matters more than the sample quality for which Ho et al. (2020) preferred the uniform weighting.

**Check an *M-step* through the critic.** A low matching loss does not show that an *M-step* succeeded, as the minimum is unknown. Nevertheless, for Equation (47) it suffices that the fitted policy raise the estimated advantage. We can check this on samples by comparing $\mathbb{E}_{\pi_{k+1}}[\hat A]$ with $\mathbb{E}_{\pi_k}[\hat A]$ under the critic, without evaluating a likelihood. The check still relies on the critic. That bound also subtracts the critic’s error, so as an alternative we would report it beside the return for every method in this family.

**When to choose a matching-loss *M-step*.** We would choose this family when the action distribution is multimodal or high-dimensional enough that a Gaussian policy cannot represent the target, as in robot manipulation and image generation. We would prefer the normalized, energy-weighted losses of GMPO and EFM, whose optima are the target, over uniformly weighted score matching. Where a Gaussian policy suffices, the canonical loop keeps the exact projection and guarantees at a lower cost per update. We would read the optimum results of this family as guarantees that degrade with the regression error and the noise-level weighting for diffusion policies, and for flow-matching policies through a Lipschitz critic, not as guarantees for a trained policy.

## 6 Code-level Optimizations for EM

In this section, we collect some of the more meaningful and explicitly stated code-level optimizations the surveyed methods make use of, such as the temperature schedules and trust-region tricks, the advantage standardization, the top-$k$ filters, and the target-network anchors and their update schedule. The *materialize-then-project* structure gives the *M-step* a target fixed during the iteration, which removes one source of instability the policy gradient must engineer around, but it does not remove the need for implementation-level care.

**Empirical setup.** We illustrate a subset of these optimizations with sweeps and ablations on MPO (Abdolmaleki, Springenberg, Tassa, et al. 2018) and V-MPO (Song et al. 2020), the two canonical EM methods for continuous control, which between them combine the dual-adaptive temperature, the top-$k$ advantage filter, decoupled *M-step* trust regions, and the target-network anchor. PPO (Schulman et al. 2017), implemented with its 37 implementation details (Huang, Dossa, Raffin, et al. 2022), is the policy-gradient reference. Every sweep changes one setting from the method’s default on three MuJoCo locomotion tasks, with three MPO seeds at $1$M steps ($3$M on Humanoid) and five V-MPO seeds at $20$M, and we report the return of the deterministic policy at the full budget, flagging differences within one s.d. over seeds (Appendix C.1).

### 6.1 E-step modifications

#### 6.1.1 Temperature and tilt control

**Dual-adaptive temperature.** With the temperature fixed, the size of the *E-step* move drifts with the reward scale, jumping too far when returns are large and crawling when they are small. MPO (Abdolmaleki, Springenberg, Tassa, et al. 2018), V-MPO (Song et al. 2020), and REPS (Peters et al. 2010) solve for the temperature through the convex dual of a KL budget instead of fixing it, keeping the *E-step* a constant divergence from the previous policy as the reward scale drifts during training. We sweep the KL budget and fixed temperatures in Table 8. The effect of the budget depended on the method. Under our default dual update for V-MPO the loosest budget of $0.5$ scored lowest on all three tasks (within one s.d. on Walker2d), consistent with a target that chases high-variance advantages and pulls away from the anchor faster than the projection can track, whereas for MPO it scored highest and a fixed $\alpha=1$ outperformed the default learned dual. Moreover, holding the divergence constant means actually solving the dual. Our V-MPO default takes a single gradient step on it per batch, which for budgets of $0.05$ and below anneals $\alpha$ instead of meeting the budget, while the exactly solved dual meets it on every batch. **Advantage standardization.** Reward scales differ across prompts and tasks, which means no temperature can sharpen the target consistently. $z$-scoring the signal within the group of sampled responses removes that dependence. Subtracting the group mean is a shift that leaves the target invariant (as $V(s)$ does in Equation (4)), while dividing by the group standard deviation $\sigma_g$ rescales the tilt to an effective temperature $\sigma_g\alpha$, removing the reward scale so that a fixed $\alpha$ sharpens the target consistently across prompts and tasks. DAR (He et al. 2025) achieves the same scale removal at the batch level, centering all samples on their group-mean baseline but dividing by the standard deviation of the whole batch. We ablate standardization in control in Table 9 and Figure 8, $z$-scoring V-MPO’s advantages over the batch and MPO’s $Q$ over the $N$ samples per state. With a learned temperature it changed little, consistent with the dual absorbing the scale, except for MPO on Walker2d, where it recovered part of the gap between the learned dual and a fixed $\alpha$. With a fixed temperature it gave V-MPO the same best $\alpha$ on all three tasks, as the scale argument predicts, but narrowed the range of $\alpha$ that trains, and for MPO it did not improve on raw $Q$. **Advantage estimation.** The tilt exponentiates an estimated advantage, so the estimator’s bias and variance pass directly into the target. MPO estimates $Q^{\pi_k}$ with Retrace (Munos et al. 2016), and V-MPO bootstraps $n$-step returns, for which our implementation uses GAE (Schulman et al. 2016). In our V-MPO sweep (Table 10) the default $\lambda=0.92$ scored at or within one s.d. of the best on all three tasks, one-step TD fell behind it on all three, and Monte Carlo returns fell far behind on Humanoid. **Residual-coupled temperature.** An externally set schedule cannot know whether the underlying critic is yet accurate enough to trust. VIREL (Fellows et al. 2019) ties the temperature to the critic’s Bellman residual, so the target stays diffuse while the value estimate is poor and sharpens toward the greedy action as the estimate improves, making exploration proportional to value inconsistency. **Annealed temperature schedule.** A constant temperature over-regularizes toward the prior even after enough evidence has accumulated to trust the signal. The visit-count schedule of MCTS-RPO (Grill et al. 2020) decreases the temperature as evidence accumulates, weakening the pull toward the prior once the signal becomes reliable. **Weight clipping.** A few samples with outsized exponential weights dominate the weighted regression and destabilize it. AWR (Peng et al. 2019) clips the exponential advantage weight. DAR (He et al. 2025) clips the product of that weight with the reference-ratio weight, $\min\big((\pi_{\mathrm{ref}}/\pi_k)^{\alpha_{\mathrm{ref}}/\alpha}e^{A/\alpha},\,w_{\mathrm{clip}}\big)$ with $\alpha=\alpha_{\mathrm{ref}}+\alpha_{\mathrm{iter}}$ (Section 5.1), so that a large ratio and a large advantage cannot compound.

#### 6.1.2 Filtering and support shaping

The hard accept-if-above-threshold gate is not an implementation trick but a defining design choice of the zero-temperature family, and Section 5.2 treats it in full. The entries here are the code-level filters and refinements applied within or alongside that gate. **Top-$k$ advantage filter.** Low-advantage samples contribute mostly noise to the weighted update, inflating the variance of the *E-step* weights. V-MPO (Song et al. 2020) keeps the top half of the batch by advantage before the reweighting and RAFT (Dong et al. 2023) keeps the highest-reward response per prompt, truncating support to cap that variance. We sweep the kept fraction in Table 11. In these runs every filtered setting scored above the unfiltered batch for V-MPO on all three tasks, with the top-half default highest throughout (within one s.d. of the next setting on Walker2d and Humanoid), and keeping the best quarter or half of MPO’s $N$ samples per state, a per-state counterpart of RAFT’s per-prompt filter, scored above MPO’s unfiltered default on all three tasks. The filter left V-MPO’s throughput unchanged, since the *M-step* and trust region run over the full batch whatever the kept fraction. **Progressive thresholds.** An acceptance bar that suited the early policy admits too many mediocre samples once the policy has improved. The original ReST (Gulcehre et al. 2023) raises the acceptance threshold across inner iterations to concentrate on higher-quality outputs as the policy improves. **Reranking inside the gate.** A noisy auxiliary signal used as a hard accept-or-reject threshold discards too much, yet ignoring it wastes information. M-STaR (Liu et al. 2025) reranks the correctness-gated set by a process-reward signal and keeps the top few, found more effective than using the signal as a hard verifier threshold.

#### 6.1.3 Anchoring the reference policy

The reference policy $\pi_k$ enters both steps, as the base measure the *E-step* tilts and the center of the *M-step* trust region, yet if it were the live policy it would move with the inner gradient steps, collapsing the trust region toward zero and leaving the materialized target without a fixed reference. MPO (Abdolmaleki, Springenberg, Tassa, et al. 2018) and V-MPO (Song et al. 2020) hold the anchor as a separate target network, a periodically hard-synced copy of the policy. The *E-step* then materializes the target and the *M-step* measures the trust region against parameters frozen for a fixed number of updates, with the off-policy variant also keeping a target critic on the same schedule for the next-state value in the Bellman target. We sweep the sync period in Table 12. For V-MPO, where the period counts batches of $8$ gradient updates, the longest period of $30$ scored lowest on all three tasks (within one s.d. on Humanoid). The result is consistent with an anchor that must stay close to the improving policy for the target and trust region to remain meaningful. In MPO the period counts single updates and sets the critic target, which adds a second constraint. Periods of $5$ to $20$ collapse on all three tasks while $1$, $30$, and the default $200$ train normally, and the anchor sync rather than the critic sync causes the collapse. In the collapsed runs the covariance KL stays far above its budget while the policy’s standard deviation runs to the bound, so the anchor must also move slowly relative to the adaptation of the trust-region multipliers. A period of $1$ switches the trust region off, as described above, yet still trains.

### 6.2 M-step modifications

#### 6.2.1 Projection direction and mechanics

**Added policy-gradient term.** The forward-KL projection discards the on-policy ratio signal that a gradient would extract from fresh data. Muesli (Hessel et al. 2021) adds a policy-gradient term alongside the distillation loss to reintroduce that signal. **Negative-likelihood branch.** A positive-only weight uses samples known to be bad through their small weights, not as negative feedback. PMPO (Abdolmaleki et al. 2025) admits dis-preferred samples through a negative-likelihood term in the *M-step*, using positive and negative feedback, which requires a sufficiently large prior-KL penalty to stay well posed. **Prior-KL direction swap.** Normalizing returns to a shared scale across heterogeneous tasks is fragile. The Dreamer 4 (Hafner et al. 2025) variant of PMPO (Abdolmaleki et al. 2025) reverses the prior-KL direction, so the *M-step* minimizes $D_{\mathrm{KL}}(\pi_\theta\,\|\,\pi_{\mathrm{prior}})$, exploiting sign-of-advantage encoding and dropping return-scale normalization.

#### 6.2.2 Trust regions

**Decoupled mean and covariance budgets.** A Gaussian trust region ties the speed of mean shifts to covariance contraction, shrinking the policy variance prematurely. Decoupled MPO (Abdolmaleki, Springenberg, Degrave, et al. 2018) splits it into separate mean and covariance budgets, which decouples the two and avoids premature variance collapse. **Decoupled hierarchical budgets.** A trust region over a mixture-of-experts policy couples the high-level gating to the low-level experts. RHPO (Wulfmeier et al. 2020) splits it into a budget on the high-level categorical (gating) distribution and separate mean and covariance budgets on the low-level components, the low-level bound applied to the KL averaged across components, constraining the gating and the experts independently. **Stop-gradient dual updates.** Optimizing the policy and the Lagrange multiplier jointly couples them and softens the constraint into a penalty. V-MPO (Song et al. 2020) enforces the trust region as a hard constraint through a stop-gradient split that updates the Lagrange multiplier from the constraint violation and the policy at the frozen multiplier. **Full-batch constraint evaluation.** If the trust region saw just the filtered top-$k$ used by the tilt, states dropped by the filter would place no constraint on the parametric move. V-MPO (Song et al. 2020) evaluates the trust-region term over the full batch even when the reweighting uses the filtered top-$k$, so the dropped states still constrain the parametric move.

## 7 Comparison and Future Directions

The EM view separates what improved behavior looks like, the materialized *E-step* target, from how the policy parameters move toward it, the *M-step* projection, and the separation lets us compare families from different domains one step at a time. Read across the five families, the evidence of Sections 4 and 5, the results of Appendix D and our sweeps and ablations support four judgments. First, whether a guarantee applies is decided by the target, that is, by the anchor and by the policy whose advantage tilts it, and not by the direction of the projection. Keeping the forward-KL fit does not keep the guarantee once the target changes source (Section 5.1). SPU keeps it with a reverse-KL fit, because its target and anchor are those of the canonical loop (Section 5.3). AWR and AWAC share their projection, and the guarantee holds for AWR, whose advantage is that of its anchor, but not for AWAC (Section 4). How much a guarantee delivers still depends on how closely the fitted policy matches the target, since that distance enters the bound of Proposition D.18 as a penalty in either direction. Second, implementation choices decide whether the stated mechanism of a method holds. The batch standardization of DAR, the greedy decoding of STaR and the guidance scale of QGPO all remove a method from the result that would otherwise describe it, and in our runs the trust region of MPO broke at some anchor sync periods (Section 4). Third, the temperature parameter that a method specifies does not by itself determine how sharp the target is, so the sharpness should be measured during training. At our default budget and dual step size, the single dual step of V-MPO left the KL budget unenforced, a gap between the constraint the method specifies and the one it met. The learned dual of MPO did set the temperature from the budget, but settled where a hand-set temperature beat it, which is a result of tuning, not a mismatch. TPO runs at the temperature it specifies, but on the raw rewards that temperature is the within-group spread of the rewards, so it varies from prompt to prompt. Logging the realized *E-step* KL, or the effective temperature on the raw signal, would expose all three. Fourth, the theory often guarantees something other than what practitioners measure. The guarantees concern the score of a verifier (Section 5.2), the sampled responses and the optimum of a matching loss (Section 5.4), while practitioners care about correct reasoning, the whole response space and a trained policy. The directions below follow from these judgments and name the experiments that would test them.

Policy gradients and EM families are related, the first differentiating returns through the policy parameters and the second regressing onto a materialized target. When the anchor is the current iterate $\pi_k=\pi_{\theta_k}$, the first gradient of the weighted-MLE projection at $\theta=\theta_k$ is $\mathbb{E}_{a\sim\pi_k}\!\big[\exp(A^{\pi_k}/\alpha)\,\nabla_\theta\log\pi_\theta(a\mid s)\big]$, which is a policy gradient with the advantage passed through the exponential tilt. Expanding the tilt, the constant term vanishes because the score function has zero mean, leaving the policy gradient rescaled by $1/\alpha$ up to higher-order corrections. The match is exact in the zero-temperature family, where STaR derives the accept-and-fine-tune update as a policy gradient on expected correctness (Equation (26)). It is also exact for the reverse-KL form of LPO, where the projection gradient at the on-policy point is the group-relative policy gradient (Qu et al. 2026). The two families agree on this first step and separate after it, and surveyed methods patch all points where they separate. The policy gradient recomputes the likelihood ratio per update and clips it to survive stale data. The *M-step* instead freezes the weight and regresses toward a fixed target, which is the stability advantage noted in Section 6. A signed advantage lets the policy gradient push the probability of a sampled action down directly as well as up, whereas the forward-KL projection has positive weights and lowers the probability of a sample through normalization, as mass moves to samples with larger weights. PMPO restores the missing explicit negative direction at the price of a forced reference KL (Section 5.3). The detached weight discards the on-policy ratio signal, which Muesli reintroduces with a policy-gradient term beside the distillation (Equation (30)). The dependence also runs in the other direction, where a projection that cannot be written as a detached-weight regression falls back on the policy gradient as its implementation. VIREL realizes the reverse-KL step by an entropy-regularized policy gradient (Section 5.3), and MaxMin-RLHF updates the policy by PPO in place of a projection (Section 5.3). Appendix D offers no guarantee on the return for these updates (Remark D.12).

We organize future directions along the taxonomy of the survey, from the canonical loop (Section 4) through the modifications to it (Section 5) to the code-level optimizations that make it practical (Section 6), and state for every direction which of the four judgments above it would test.

**The canonical loop.** Directions at the level of the loop are the most general, as all families of Section 5 inherit them. The first is the relationship to policy gradients, which lies outside the four judgments. As suggested by the above discussions, the two families already interleave. It remains open whether a more general framework unifies materialized-target regression with ratio-based gradients, and whether the *materialize-then-project* loop can stabilize policy gradients while preserving their on-policy ratio signal. The second is how the *E-step* tilt behaves as reward signals grow richer, from scalar returns through verifiable correctness to process rewards and learned verifiers, and which tilts preserve the guarantees of Appendix D. This direction tests the first judgment, since a richer reward changes the target and with it what the guarantee covers. The steady arrival of new instantiations, with recent works pending peer review including EM-NeSy (Seibt et al. 2026) on neuro-symbolic learning, together with the verifiable-reward work of Qu et al. (2026), Kaddour (2026) and Lee et al. (2025), all now folded into Sections 5.1 and 5.2, suggests the canonical view will continue to absorb new domains and policy classes.

**Modifications to the loop.** Qu et al. (2026) and concurrent work bring the group-relative family of verifiable-reward language-model training into the *materialize-then-project* loop. Kaddour (2026) does so with a different anchor, and Section 5.1 describes both methods. These results establish the structure of the family. The same group-relative signal serves as the *weight* of a policy gradient and as the *target* of an EM projection. The target on the $K$ candidates is the *E-step* tilt of Equation (4) restricted to the sampled set. They leave two problems open. The first is the gap between the sampled simplex $\Delta^{K-1}$ and the full response space. Qu et al. (2026) prove their improvement bound for the listwise objective on $\Delta^{K-1}$. They reach the full space in the idealized limit $K\to\infty$, so the cost of a finite $K$ is not quantified. This gap is an instance of the fourth judgment. The second problem concerns the projection. Their bound allows an inexact projection at a cost linear in its total-variation error. Proposition D.18 gives a bound of this form, with a Jeffreys-divergence gain, on the expected return over the full state and action spaces. The open problem is to control that error under the state distribution of the new policy, which the bound requires. The *M-step* reduces it under its own training distribution, so the guarantee does not extend to the state distribution of the new policy, again an instance of the fourth judgment. A further problem is to extend the bound to the *M-steps* of Section 5.3, and the first judgment suggests that the target and anchor, more than the divergence, decide whether the extension can succeed. Another opening lies in the generative-policy family (Section 5.4), where the weighted matching loss stands in for the exact weighted-MLE projection. Tightening this surrogate, or characterizing when it tracks the exact projection closely enough to inherit the guarantees of Appendix D, is left open by our analysis, and would test the fourth judgment, as the results of this family concern the optimum of the loss (Section 5.4).

**Code-level optimizations.** The open question is whether an optimization is specific to the task, the model class, or the reward signal, or is instead a generalizable stabilizer of the loop. The dual-adaptive temperature, for example, arose in continuous control (MPO, V-MPO) and within-group standardization in language-model training, yet both counter the drift of the *E-step* tilt with reward scale. Carried into control, standardization changes little in most of our runs once a learned dual sets the temperature (Appendix C.3), consistent with the two doing one job. To our knowledge, no dual on an *E-step* KL budget has been tried in group-relative language-model training. Trying one would test the third judgment, and so would reporting the realized *E-step* KL against the budget wherever a dual sets the temperature, since the default dual step we used for V-MPO left the budget unenforced (Section 4). Our sweeps and ablations (Appendix C) isolate individual optimizations at small scale by design. A systematic study of their relative importance and their interactions at scale would be a valuable contribution to the field, and would test the second judgment at scale. This judgment also calls for guarantees stated for algorithms as they are run, with the batch standardization, greedy decoding or guidance scale that practitioners add, and for reporting beside the return the settings that decide whether a mechanism holds, such as the anchor sync period and the wall-clock cost. Finally, shared implementations and benchmarks of the surveyed methods, spanning control and generative models, would give the EM family the reference implementations and baselines that CleanRL (Huang, Dossa, Ye, et al. 2022) and Stable-Baselines3 (Raffin et al. 2021) provide for model-free deep RL. For control, Acme (Hoffman et al. 2020) already provides distributed implementations of MPO and CRR. Beyond it, the surveyed methods are spread across codebases specific to their domain, with their own defaults for the settings that decide whether a mechanism holds, so their results are hard to compare across families. A common codebase that exposes these settings and logs the realized *E-step* KL for every method would test the second and third judgments across families. Our single-file implementations of MPO and V-MPO (Section 4) are a first step toward it, and running our MPO beside the distributed MPO of Acme would show how the wall-clock ranking of Table 14 changes with the number of actors.

## 8 Conclusions

In this survey paper, we covered expectation-maximization methods for policy optimization, unified by the *materialize-then-project* loop. EM-based policy optimization spans a variety of policy classes, task settings, and reward signals, from continuous control and robotic manipulation through offline reinforcement learning, preference-based alignment of language models, and self-training on verifiable-reward reasoning, most recently reaching the expressive generative policies of diffusion and flow matching. We further summarized the existing studies that modify the *E-step* and/or the *M-step*, organized by how far they depart from the canonical loop. We finally presented the code-level optimizations for practical performance, from temperature control and advantage filtering to trust regions and reference-policy anchoring, and illustrated a subset with reproducible sweeps and ablations on MPO and V-MPO across three continuous-control tasks.

## Acknowledgments

This work was supported in part by the Engineering and Physical Sciences Research Council (EPSRC) through the [AI Hub in Generative Models](https://www.genai.ac.uk/) \[grant number EP/Y028805/1\], and by an EPSRC Doctoral Landscape Award (DLA) from UK Research and Innovation (UKRI). We would like to also acknowledge the assistance given by Research IT and the use of the Computational Shared Facility (CSF3) at The University of Manchester.

## References

Abdolmaleki, Abbas, Sandy H. Huang, Leonard Hasenclever, et al. 2020. “A Distributional View on Multi-Objective Policy Optimization.” *Proceedings of the 37th International Conference on Machine Learning (ICML)*, 11–22. <https://proceedings.mlr.press/v119/abdolmaleki20a.html>.

Abdolmaleki, Abbas, Bilal Piot, Bobak Shahriari, et al. 2025. “Learning from Negative Feedback, or Positive Feedback or Both.” *International Conference on Learning Representations (ICLR)*. <https://openreview.net/forum?id=4FVGowGzQb>.

Abdolmaleki, Abbas, Bob Price, Nuno Lau, Luis Paulo Reis, and Gerhard Neumann. 2017. “Deriving and Improving CMA-ES with Information Geometric Trust Regions.” *Proceedings of the Genetic and Evolutionary Computation Conference* (New York, NY, USA), GECCO ’17, 657–64. <https://doi.org/10.1145/3071178.3071252>.

Abdolmaleki, Abbas, Jost Tobias Springenberg, Jonas Degrave, et al. 2018. *Relative Entropy Regularized Policy Iteration*. <https://arxiv.org/abs/1812.02256>.

Abdolmaleki, Abbas, Jost Tobias Springenberg, Yuval Tassa, Remi Munos, Nicolas Heess, and Martin Riedmiller. 2018. “Maximum a Posteriori Policy Optimisation.” *International Conference on Learning Representations (ICLR)*. <https://openreview.net/forum?id=S1ANxQW0b>.

Anthony, Thomas, Zheng Tian, and David Barber. 2017. “Thinking Fast and Slow with Deep Learning and Tree Search.” *Advances in Neural Information Processing Systems (NeurIPS)* 30: 5360–70. <https://proceedings.neurips.cc/paper/2017/hash/d8e1344e27a5b08cdfd5d027d9b8d6de-Abstract.html>.

Azar, Mohammad Gheshlaghi, Vicenç Gómez, and Hilbert J. Kappen. 2012. “Dynamic Policy Programming.” *Journal of Machine Learning Research* 13: 3207–45. <https://www.jmlr.org/papers/v13/azar12a.html>.

Balakrishnan, Sivaraman, Martin J. Wainwright, and Bin Yu. 2017. “Statistical Guarantees for the EM Algorithm: From Population to Sample-Based Analysis.” *The Annals of Statistics* 45 (1): 77–120. <https://doi.org/10.1214/16-AOS1435>.

Benton, Joe, Valentin De Bortoli, Arnaud Doucet, and George Deligiannidis. 2024. “Nearly $d$-Linear Convergence Bounds for Diffusion Models via Stochastic Localization.” *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/2308.03686>.

Benton, Joe, George Deligiannidis, and Arnaud Doucet. 2024. “Error Bounds for Flow Matching Methods.” *Transactions on Machine Learning Research*. <https://arxiv.org/abs/2305.16860>.

Bertsekas, Dimitri P., and John N. Tsitsiklis. 2000. “Gradient Convergence in Gradient Methods with Errors.” *SIAM Journal on Optimization* 10 (3): 627–42. <https://doi.org/10.1137/S1052623497331063>.

Black, Kevin, Michael Janner, Yilun Du, Ilya Kostrikov, and Sergey Levine. 2024. “Training Diffusion Models with Reinforcement Learning.” *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/2305.13301>.

Blei, David M., Alp Kucukelbir, and Jon D. McAuliffe. 2017. “Variational Inference: A Review for Statisticians.” *Journal of the American Statistical Association* 112 (518): 859–77. <https://doi.org/10.1080/01621459.2017.1285773>.

Bradley, Ralph Allan, and Milton E. Terry. 1952. “Rank Analysis of Incomplete Block Designs: I. The Method of Paired Comparisons.” *Biometrika* 39 (3/4): 324–45. <https://www.jstor.org/stable/2334029>.

Cao, Boxi, Keming Lu, Xinyu Lu, et al. 2024. *Towards Scalable Automated Alignment of LLMs: A Survey*. <https://arxiv.org/abs/2406.01252>.

Chakraborty, Souradip, Jiahao Qiu, Hui Yuan, et al. 2024. “MaxMin-RLHF: Alignment with Diverse Human Preferences.” *Proceedings of the 41st International Conference on Machine Learning (ICML)*, 6116–35. <https://proceedings.mlr.press/v235/chakraborty24b.html>.

Chang, Fu-Chieh, Yu-Ting Lee, Hui-Ying Shih, Yi Hsuan Tseng, and Pei-Yuan Wu. 2025. “RL-STaR: Theoretical Analysis of Reinforcement Learning Frameworks for Self-Taught Reasoner.” *ICLR 2025 Workshop on Reasoning and Planning for Large Language Models*. <https://openreview.net/forum?id=Oo2XthxKB9>.

Chen, Sitan, Sinho Chewi, Jerry Li, Yuanzhi Li, Adil Salim, and Anru R. Zhang. 2023. “Sampling Is as Easy as Learning the Score: Theory for Diffusion Models with Minimal Data Assumptions.” *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/2209.11215>.

Chi, Cheng, Siyuan Feng, Yilun Du, et al. 2023. “Diffusion Policy: Visuomotor Policy Learning via Action Diffusion.” *Robotics: Science and Systems (RSS)*. <https://www.roboticsproceedings.org/rss19/p026.pdf>.

Christiano, Paul F, Jan Leike, Tom Brown, Miljan Martic, Shane Legg, and Dario Amodei. 2017. “Deep Reinforcement Learning from Human Preferences.” *Advances in Neural Information Processing Systems* 30.

Coulom, Rémi. 2007. “Efficient Selectivity and Backup Operators in Monte-Carlo Tree Search.” *Computers and Games (CG 2006)*, Lecture notes in computer science, vol. 4630: 72–83. <https://doi.org/10.1007/978-3-540-75538-8_7>.

Csiszár, Imre. 1963. “Eine Informationstheoretische Ungleichung Und Ihre Anwendung Auf Den Beweis Der Ergodizität von Markoffschen Ketten.” *Magyar Tud. Akad. Mat. Kutató Int. Közl.* 8: 85–108.

Dai, Zihang, Zhilin Yang, Yiming Yang, Jaime Carbonell, Quoc V. Le, and Ruslan Salakhutdinov. 2019. “Transformer-XL: Attentive Language Models Beyond a Fixed-Length Context.” *Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics (ACL)*, 2978–88. <https://doi.org/10.18653/v1/P19-1285>.

Dayan, Peter, and Geoffrey E. Hinton. 1997. “Using Expectation-Maximization for Reinforcement Learning.” *Neural Computation* 9 (2): 271–78. <https://doi.org/10.1162/neco.1997.9.2.271>.

Deisenroth, Marc P., Gerhard Neumann, and Jan Peters. 2013. “A Survey on Policy Search for Robotics.” *Foundations and Trends in Robotics* 2 (1–2): 1–142. <https://doi.org/10.1561/2300000021>.

Dempster, A. P., N. M. Laird, and D. B. Rubin. 1977. “Maximum Likelihood from Incomplete Data via the EM Algorithm.” *Journal of the Royal Statistical Society. Series B (Methodological)* 39 (1): 1–38.

Ding, Shutong, Ke Hu, Zhenhao Zhang, et al. 2024. “Diffusion-Based Reinforcement Learning via q-Weighted Variational Policy Optimization.” *The Thirty-Eighth Annual Conference on Neural Information Processing Systems*. <https://openreview.net/forum?id=UWUUVKtKeu>.

Dong, Hanze, Wei Xiong, Deepanshu Goyal, et al. 2023. “RAFT: Reward rAnked FineTuning for Generative Foundation Model Alignment.” *Transactions on Machine Learning Research*. <https://openreview.net/forum?id=m7p5O7zblY>.

Fellows, Matthew, Anuj Mahajan, Tim G. J. Rudner, and Shimon Whiteson. 2019. “VIREL: A Variational Inference Framework for Reinforcement Learning.” *Advances in Neural Information Processing Systems (NeurIPS)* 32. <https://proceedings.neurips.cc/paper/2019/hash/582967e09f1b30ca2539968da0a174fa-Abstract.html>.

Geist, Matthieu, Bruno Scherrer, and Olivier Pietquin. 2019. “A Theory of Regularized Markov Decision Processes.” *Proceedings of the 36th International Conference on Machine Learning (ICML)*, Proceedings of machine learning research, vol. 97: 2160–69. <https://arxiv.org/abs/1901.11275>.

Genest, Christian, and James V. Zidek. 1986. “Combining Probability Distributions: A Critique and an Annotated Bibliography.” *Statistical Science* 1 (1): 114–35. <https://doi.org/10.1214/ss/1177013825>.

Ghadimi, Saeed, and Guanghui Lan. 2013. “Stochastic First- and Zeroth-Order Methods for Nonconvex Stochastic Programming.” *SIAM Journal on Optimization* 23 (4): 2341–68. <https://doi.org/10.1137/120880811>.

Grill, Jean-Bastien, Florent Altché, Yunhao Tang, et al. 2020. “Monte-Carlo Tree Search as Regularized Policy Optimization.” *Proceedings of the 37th International Conference on Machine Learning (ICML)*, 3769–78. <https://proceedings.mlr.press/v119/grill20a.html>.

Gulcehre, Caglar, Tom Le Paine, Srivatsan Srinivasan, et al. 2023. *Reinforced Self-Training (ReST) for Language Modeling*. <https://arxiv.org/abs/2308.08998>.

Guo, Daya, Dejian Yang, Haowei Zhang, et al. 2025. “DeepSeek-R1 Incentivizes Reasoning in LLMs Through Reinforcement Learning.” *Nature* 645: 633–38. <https://doi.org/10.1038/s41586-025-09422-z>.

Haarnoja, Tuomas, Aurick Zhou, Pieter Abbeel, and Sergey Levine. 2018. “Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor.” *Proceedings of the 35th International Conference on Machine Learning (ICML)*, 1861–70. <https://proceedings.mlr.press/v80/haarnoja18b.html>.

Haarnoja, Tuomas, Aurick Zhou, Kristian Hartikainen, et al. 2018. *Soft Actor-Critic Algorithms and Applications*. <https://arxiv.org/abs/1812.05905>.

Hafner, Danijar, Wilson Yan, and Timothy Lillicrap. 2025. *Training Agents Inside of Scalable World Models*. <https://arxiv.org/abs/2509.24527>.

Han, Jiaqi, Mingjian Jiang, Yuxuan Song, Stefano Ermon, and Minkai Xu. 2025. “$f$-PO: Generalizing Preference Optimization with $f$-Divergence Minimization.” *Proceedings of the 28th International Conference on Artificial Intelligence and Statistics (AISTATS)*, PMLR, vol. 258: 1144–52. <https://proceedings.mlr.press/v258/han25a.html>.

He, Li, He Zhao, Stephen Wan, Dadong Wang, Lina Yao, and Tongliang Liu. 2025. *Direct Advantage Regression: Aligning LLMs with Online AI Reward*. <https://arxiv.org/abs/2504.14177>.

Heskes, Tom. 1998. “Selecting Weighting Factors in Logarithmic Opinion Pools.” *Advances in Neural Information Processing Systems (NeurIPS)* 10: 266–72. <https://proceedings.neurips.cc/paper_files/paper/1997/hash/59f51fd6937412b7e56ded1ea2470c25-Abstract.html>.

Hessel, Matteo, Ivo Danihelka, Fabio Viola, et al. 2021. “Muesli: Combining Improvements in Policy Optimization.” *Proceedings of the 38th International Conference on Machine Learning (ICML)*, 4214–26. <https://proceedings.mlr.press/v139/hessel21a.html>.

Hewitt, Luke B., Tuan Anh Le, and Joshua B. Tenenbaum. 2020. “Learning to Learn Generative Programs with Memoised Wake-Sleep.” *Proceedings of the 36th Conference on Uncertainty in Artificial Intelligence (UAI)*, 1278–87. <https://proceedings.mlr.press/v124/hewitt20a.html>.

Hinton, Geoffrey E. 1989. “Connectionist Learning Procedures.” *Artificial Intelligence* 40 (1–3): 185–234. <https://doi.org/10.1016/0004-3702(89)90049-0>.

Ho, Jonathan, Ajay Jain, and Pieter Abbeel. 2020. “Denoising Diffusion Probabilistic Models.” *Advances in Neural Information Processing Systems (NeurIPS)*, 6840–51.

Hoffman, Matthew W., Bobak Shahriari, John Aslanides, et al. 2020. “Acme: A Research Framework for Distributed Reinforcement Learning.” *arXiv Preprint arXiv:2006.00979*. <https://arxiv.org/abs/2006.00979>.

Huang, Shengyi, Rousslan Fernand Julien Dossa, Antonin Raffin, Anssi Kanervisto, and Weixun Wang. 2022. “The 37 Implementation Details of Proximal Policy Optimization.” *ICLR Blog Track*. <https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/>.

Huang, Shengyi, Rousslan Fernand Julien Dossa, Chang Ye, et al. 2022. “CleanRL: High-Quality Single-File Implementations of Deep Reinforcement Learning Algorithms.” *Journal of Machine Learning Research* 23 (274): 1–18. <http://jmlr.org/papers/v23/21-1342.html>.

Ji, Haozhe, Cheng Lu, Yilin Niu, et al. 2024. “Towards Efficient Exact Optimization of Language Model Alignment.” *Proceedings of the 41st International Conference on Machine Learning (ICML)*, 21648–71. <https://proceedings.mlr.press/v235/ji24c.html>.

Kaddour, Jean. 2026. *Target Policy Optimization*. <https://arxiv.org/abs/2604.06159>.

Kakade, Sham M. 2001. “A Natural Policy Gradient.” *Advances in Neural Information Processing Systems (NeurIPS)* 14: 1531–38. <https://proceedings.neurips.cc/paper_files/paper/2001/hash/4b86abe48d358ecf194c56c69108433e-Abstract.html>.

Kakade, Sham, and John Langford. 2002. “Approximately Optimal Approximate Reinforcement Learning.” *Proceedings of the 19th International Conference on Machine Learning (ICML)*, 267–74.

Kappen, Hilbert J., Vicenç Gómez, and Manfred Opper. 2012. “Optimal Control as a Graphical Model Inference Problem.” *Machine Learning* 87 (2): 159–82. <https://doi.org/10.1007/s10994-012-5278-7>.

Kaufmann, Timo, Paul Weng, Viktor Bengs, and Eyke Hüllermeier. 2025. “A Survey of Reinforcement Learning from Human Feedback.” *Transactions on Machine Learning Research*. <https://openreview.net/forum?id=f7OkIurx4b>.

Kober, Jens, and Jan Peters. 2008. “Policy Search for Motor Primitives in Robotics.” *Advances in Neural Information Processing Systems (NeurIPS)* 21. <https://papers.nips.cc/paper_files/paper/2008/hash/7647966b7343c29048673252e490f736-Abstract.html>.

Kocsis, Levente, and Csaba Szepesvári. 2006. “Bandit Based Monte-Carlo Planning.” *Proceedings of the 17th European Conference on Machine Learning (ECML)*, Lecture notes in computer science, vol. 4212: 282–93. <https://doi.org/10.1007/11871842_29>.

Kostrikov, Ilya, Ashvin Nair, and Sergey Levine. 2022. “Offline Reinforcement Learning with Implicit q-Learning.” *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/2110.06169>.

Kozakowski, Piotr, Łukasz Kaiser, Henryk Michalewski, Afroz Mohiuddin, and Katarzyna Kańska. 2022. “Q-Value Weighted Regression: Reinforcement Learning with Limited Data.” *International Joint Conference on Neural Networks (IJCNN)*. <https://doi.org/10.1109/IJCNN55064.2022.9892633>.

Lai, Chieh-Hsin, Yang Song, Dongjun Kim, Yuki Mitsufuji, and Stefano Ermon. 2025. “The Principles of Diffusion Models.” *arXiv Preprint arXiv:2510.21890*.

Lan, Guanghui. 2023. “Policy Mirror Descent for Reinforcement Learning: Linear Convergence, New Sampling Complexity, and Generalized Problem Classes.” *Mathematical Programming* 198: 1059–106. <https://doi.org/10.1007/s10107-022-01816-5>.

Lee, Junghyun, Branislav Kveton, Anup Rao, et al. 2025. *Learning to Reason in LLMs by Expectation Maximization*. <https://arxiv.org/abs/2512.20169>.

Levine, Sergey. 2018. *Reinforcement Learning and Control as Probabilistic Inference: Tutorial and Review*. <https://arxiv.org/abs/1805.00909>.

Lipman, Yaron, Ricky T. Q. Chen, Heli Ben-Hamu, Maximilian Nickel, and Matthew Le. 2023. “Flow Matching for Generative Modeling.” *The Eleventh International Conference on Learning Representations*. <https://openreview.net/forum?id=PqvMRDCJT9t>.

Lipman, Yaron, Marton Havasi, Peter Holderrieth, et al. 2024. *Flow Matching Guide and Code*. <https://arxiv.org/abs/2412.06264>.

Liu, Wei, Junlong Li, Xiwen Zhang, Fan Zhou, Yu Cheng, and Junxian He. 2025. “Diving into Self-Evolving Training for Multimodal Reasoning.” *Proceedings of the 42nd International Conference on Machine Learning (ICML)*, 38842–56. <https://proceedings.mlr.press/v267/liu25aj.html>.

Lu, Cheng, Huayu Chen, Jianfei Chen, Hang Su, Chongxuan Li, and Jun Zhu. 2023. “Contrastive Energy Prediction for Exact Energy-Guided Diffusion Sampling in Offline Reinforcement Learning.” *Proceedings of the 40th International Conference on Machine Learning (ICML)*, Proceedings of machine learning research, vol. 202. <https://arxiv.org/abs/2304.12824>.

Moerland, Thomas M., Joost Broekens, Aske Plaat, and Catholijn M. Jonker. 2022. “A Unifying Framework for Reinforcement Learning and Planning.” *Frontiers in Artificial Intelligence* 5: 908353. <https://doi.org/10.3389/frai.2022.908353>.

Munos, Rémi, Tom Stepleton, Anna Harutyunyan, and Marc G. Bellemare. 2016. “Safe and Efficient Off-Policy Reinforcement Learning.” *Advances in Neural Information Processing Systems (NeurIPS)* 29. <https://proceedings.neurips.cc/paper/2016/hash/c3992e9a68c5ae12bd18488bc579b30d-Abstract.html>.

Naesseth, Christian A., Fredrik Lindsten, and David Blei. 2020. “Markovian Score Climbing: Variational Inference with KL($p\|q$).” *Advances in Neural Information Processing Systems (NeurIPS)* 33. <https://proceedings.neurips.cc/paper/2020/hash/b20706935de35bbe643733f856d9e5d6-Abstract.html>.

Nair, Ashvin, Abhishek Gupta, Murtaza Dalal, and Sergey Levine. 2020. *AWAC: Accelerating Online Reinforcement Learning with Offline Datasets*. <https://arxiv.org/abs/2006.09359>.

Neal, Radford M., and Geoffrey E. Hinton. 1998. “A View of the EM Algorithm That Justifies Incremental, Sparse, and Other Variants.” In *Learning in Graphical Models*, edited by Michael I. Jordan. Kluwer Academic Publishers. <https://doi.org/10.1007/978-94-011-5014-9_12>.

Neumann, Gerhard, and Jan Peters. 2008. “Fitted Q-Iteration by Advantage Weighted Regression.” *Advances in Neural Information Processing Systems 21 (NeurIPS)*, 1177–84. <https://proceedings.neurips.cc/paper/2008/hash/f79921bbae40a577928b76d2fc3edc2a-Abstract.html>.

Norouzi, Mohammad, Samy Bengio, Zhifeng Chen, et al. 2016. “Reward Augmented Maximum Likelihood for Neural Structured Prediction.” *Advances in Neural Information Processing Systems (NeurIPS)* 29. <https://proceedings.neurips.cc/paper/2016/hash/2f885d0fbe2e131bfc9d98363e55d1d4-Abstract.html>.

O’Donoghue, Brendan, Ian Osband, and Catalin Ionescu. 2020. “Making Sense of Reinforcement Learning and Probabilistic Inference.” *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/2001.00805>.

Ouyang, Long, Jeffrey Wu, Xu Jiang, et al. 2022. “Training Language Models to Follow Instructions with Human Feedback.” *Advances in Neural Information Processing Systems* 35: 27730–44.

Parisotto, Emilio, H. Francis Song, Jack W. Rae, et al. 2020. “Stabilizing Transformers for Reinforcement Learning.” *Proceedings of the 37th International Conference on Machine Learning (ICML)*, 7487–98. <https://proceedings.mlr.press/v119/parisotto20a.html>.

Park, Seohong, Qiyang Li, and Sergey Levine. 2025. “Flow q-Learning.” *Forty-Second International Conference on Machine Learning*. <https://openreview.net/forum?id=KVf2SFL1pi>.

Peng, Xue Bin, Aviral Kumar, Grace Zhang, and Sergey Levine. 2019. *Advantage-Weighted Regression: Simple and Scalable Off-Policy Reinforcement Learning*. <https://arxiv.org/abs/1910.00177>.

Peters, Jan, Katharina Mülling, and Yasemin Altun. 2010. “Relative Entropy Policy Search.” *Proceedings of the 24th AAAI Conference on Artificial Intelligence (AAAI)*, 1607–12. <https://doi.org/10.1609/aaai.v24i1.7727>.

Peters, Jan, and Stefan Schaal. 2007. “Reinforcement Learning by Reward-Weighted Regression for Operational Space Control.” *Proceedings of the 24th International Conference on Machine Learning (ICML)*, 745–50. <https://doi.org/10.1145/1273496.1273590>.

Phan, Du, Matthew D. Hoffman, David Dohan, et al. 2023. “Training Chain-of-Thought via Latent-Variable Inference.” *Advances in Neural Information Processing Systems (NeurIPS)* 36. <https://proceedings.neurips.cc/paper_files/paper/2023/hash/e69a9560c450ca76584d9eb37e7f5ae8-Abstract-Conference.html>.

Prudencio, Rafael Figueiredo, Marcos R. O. A. Máximo, and Esther Luna Colombini. 2024. “A Survey on Offline Reinforcement Learning: Taxonomy, Review, and Open Problems.” *IEEE Transactions on Neural Networks and Learning Systems* 35 (8): 10237–57. <https://doi.org/10.1109/TNNLS.2023.3250269>.

Qu, Yun, Qi Wang, Yixiu Mao, et al. 2026. *Listwise Policy Optimization: Group-Based RLVR as Target-Projection on the LLM Response Simplex*. <https://arxiv.org/abs/2605.06139>.

Rafailov, Rafael, Archit Sharma, Eric Mitchell, Christopher D. Manning, Stefano Ermon, and Chelsea Finn. 2023. “Direct Preference Optimization: Your Language Model Is Secretly a Reward Model.” *Advances in Neural Information Processing Systems (NeurIPS)* 36. <https://proceedings.neurips.cc/paper_files/paper/2023/hash/a85b405ed65c6477a4fe8302b5e06ce7-Abstract-Conference.html>.

Raffin, Antonin, Ashley Hill, Adam Gleave, Anssi Kanervisto, Maximilian Ernestus, and Noah Dormann. 2021. “Stable-Baselines3: Reliable Reinforcement Learning Implementations.” *Journal of Machine Learning Research* 22 (268): 1–8. <http://jmlr.org/papers/v22/20-1364.html>.

Rawlik, Konrad, Marc Toussaint, and Sethu Vijayakumar. 2012. “On Stochastic Optimal Control and Reinforcement Learning by Approximate Inference.” *Proceedings of Robotics: Science and Systems VIII (RSS)*. <https://www.roboticsproceedings.org/rss08/p45.html>.

Ren, Allen Z., Justin Lidard, Lars Ankile, et al. 2025. “Diffusion Policy Policy Optimization.” *International Conference on Learning Representations (ICLR)*. <https://openreview.net/forum?id=mEpqHvbD2h>.

Robbins, Herbert, and Sutton Monro. 1951. “A Stochastic Approximation Method.” *The Annals of Mathematical Statistics* 22 (3): 400–407. <https://doi.org/10.1214/aoms/1177729586>.

Rosin, Christopher D. 2011. “Multi-Armed Bandits with Episode Context.” *Annals of Mathematics and Artificial Intelligence* 61 (3): 203–30. <https://doi.org/10.1007/s10472-011-9258-6>.

Salemi, Alireza, Cheng Li, Mingyang Zhang, et al. 2025. *Reasoning-Enhanced Self-Training for Long-Form Personalized Text Generation*. <https://arxiv.org/abs/2501.04167>.

Schrittwieser, Julian, Ioannis Antonoglou, Thomas Hubert, et al. 2020. “Mastering Atari, Go, Chess and Shogi by Planning with a Learned Model.” *Nature* 588 (7839): 604–9. <https://doi.org/10.1038/s41586-020-03051-4>.

Schulman, John, Sergey Levine, Pieter Abbeel, Michael Jordan, and Philipp Moritz. 2015. “Trust Region Policy Optimization.” *Proceedings of the 32nd International Conference on Machine Learning (ICML)*, 1889–97. <https://proceedings.mlr.press/v37/schulman15.html>.

Schulman, John, Philipp Moritz, Sergey Levine, Michael I. Jordan, and Pieter Abbeel. 2016. “High-Dimensional Continuous Control Using Generalized Advantage Estimation.” *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/1506.02438>.

Schulman, John, Filip Wolski, Prafulla Dhariwal, Alec Radford, and Oleg Klimov. 2017. *Proximal Policy Optimization Algorithms*. <https://arxiv.org/abs/1707.06347>.

Seibt, Annegret, Luc De Raedt, and Giuseppe Marra. 2026. *EM-NeSy: Expectation Maximization for Neurosymbolic Learning*. <https://arxiv.org/abs/2606.14463>.

Shahriari, Bobak, Abbas Abdolmaleki, Arunkumar Byravan, et al. 2022. *Revisiting Gaussian Mixture Critics in Off-Policy Reinforcement Learning: A Sample-Based Approach*. <https://arxiv.org/abs/2204.10256>.

Shao, Zhihong, Peiyi Wang, Qihao Zhu, et al. 2024. *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*. <https://arxiv.org/abs/2402.03300>.

Silver, David, Thomas Hubert, Julian Schrittwieser, et al. 2018. “A General Reinforcement Learning Algorithm That Masters Chess, Shogi, and Go Through Self-Play.” *Science* 362 (6419): 1140–44. <https://doi.org/10.1126/science.aar6404>.

Singh, Avi, John D. Co-Reyes, Rishabh Agarwal, et al. 2024. “Beyond Human Data: Scaling Self-Training for Problem-Solving with Language Models.” *Transactions on Machine Learning Research*. <https://openreview.net/forum?id=lNAyUngGFK>.

Sohl-Dickstein, Jascha, Eric Weiss, Niru Maheswaranathan, and Surya Ganguli. 2015. “Deep Unsupervised Learning Using Nonequilibrium Thermodynamics.” *Proceedings of the 32nd International Conference on Machine Learning (ICML)* (Lille, France), Proceedings of Machine Learning Research, vol. 37: 2256–65.

Song, H. Francis, Abbas Abdolmaleki, Jost Tobias Springenberg, et al. 2020. “V-MPO: On-Policy Maximum a Posteriori Policy Optimization for Discrete and Continuous Control.” *International Conference on Learning Representations (ICLR)*. <https://openreview.net/forum?id=SylOlp4FvH>.

Song, Yang, Conor Durkan, Iain Murray, and Stefano Ermon. 2021. “Maximum Likelihood Training of Score-Based Diffusion Models.” *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2101.09258>.

Stiennon, Nisan, Long Ouyang, Jeffrey Wu, et al. 2020. “Learning to Summarize with Human Feedback.” *Advances in Neural Information Processing Systems* 33: 3008–21.

Sun, Wen, Geoffrey J Gordon, Byron Boots, and J. Bagnell. 2018. “Dual Policy Iteration.” In *Advances in Neural Information Processing Systems*, edited by S. Bengio, H. Wallach, H. Larochelle, K. Grauman, N. Cesa-Bianchi, and R. Garnett, vol. 31. Curran Associates, Inc. <https://proceedings.neurips.cc/paper_files/paper/2018/file/15e122e839dfdaa7ce969536f94aecf6-Paper.pdf>.

Sutton, Richard S., and Andrew G. Barto. 2018. *Reinforcement Learning: An Introduction*. 2nd ed. MIT Press.

Sutton, Richard S., David McAllester, Satinder Singh, and Yishay Mansour. 2000. “Policy Gradient Methods for Reinforcement Learning with Function Approximation.” *Advances in Neural Information Processing Systems (NeurIPS)* 12: 1057–63. <https://proceedings.neurips.cc/paper/1999/hash/464d828b85b0bed98e80ade0a5c43b0f-Abstract.html>.

Toussaint, Marc. 2009. “Robot Trajectory Optimization Using Approximate Inference.” *Proceedings of the 26th International Conference on Machine Learning (ICML)*, 1049–56. <https://doi.org/10.1145/1553374.1553508>.

Toussaint, Marc, and Amos Storkey. 2006. “Probabilistic Inference for Solving Discrete and Continuous State Markov Decision Processes.” *Proceedings of the 23rd International Conference on Machine Learning (ICML)*, 945–52. <https://doi.org/10.1145/1143844.1143963>.

Touvron, Hugo, Louis Martin, Kevin Stone, et al. 2023. *Llama 2: Open Foundation and Fine-Tuned Chat Models*. <https://arxiv.org/abs/2307.09288>.

Vieillard, Nino, Tadashi Kozuno, Bruno Scherrer, Olivier Pietquin, Rémi Munos, and Matthieu Geist. 2020. “Leverage the Average: An Analysis of KL Regularization in Reinforcement Learning.” *Advances in Neural Information Processing Systems (NeurIPS)* 33. <https://arxiv.org/abs/2003.14089>.

Vuong, Quan, Yiming Zhang, and Keith W. Ross. 2019. “Supervised Policy Update for Deep Reinforcement Learning.” *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/1805.11706>.

Wang, Qing, Jiechao Xiong, Lei Han, Peng Sun, Han Liu, and Tong Zhang. 2018. “Exponentially Weighted Imitation Learning for Batched Historical Data.” *Advances in Neural Information Processing Systems 31 (NeurIPS)*. <https://proceedings.neurips.cc/paper_files/paper/2018/hash/4aec1b3435c52abbdf8334ea0e7141e0-Abstract.html>.

Wang, Zhichao, Bin Bi, Shiva Kumar Pentyala, et al. 2024. *A Comprehensive Survey of LLM Alignment Techniques: RLHF, RLAIF, PPO, DPO and More*. <https://arxiv.org/abs/2407.16216>.

Wang, Ziyu, Alexander Novikov, Konrad Żołna, et al. 2020. “Critic Regularized Regression.” *Advances in Neural Information Processing Systems (NeurIPS)*. <https://proceedings.neurips.cc/paper/2020/hash/588cb956d6bbe67078f29f8de420a13d-Abstract.html>.

Watkins, Christopher J. C. H., and Peter Dayan. 1992. “Q-Learning.” *Machine Learning* 8 (3–4): 279–92. <https://doi.org/10.1007/BF00992698>.

Wei, Greg C. G., and Martin A. Tanner. 1990. “A Monte Carlo Implementation of the EM Algorithm and the Poor Man’s Data Augmentation Algorithms.” *Journal of the American Statistical Association* 85 (411): 699–704.

Williams, Ronald J. 1992. “Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning.” *Machine Learning* 8 (3–4): 229–56.

Wirth, Christian, Johannes Fürnkranz, and Gerhard Neumann. 2016. “Model-Free Preference-Based Reinforcement Learning.” *Proceedings of the 30th AAAI Conference on Artificial Intelligence (AAAI)*, 2222–28. <https://doi.org/10.1609/aaai.v30i1.10269>.

Wu, C. F. Jeff. 1983. “On the Convergence Properties of the EM Algorithm.” *The Annals of Statistics* 11 (1): 95–103. <https://doi.org/10.1214/aos/1176346060>.

Wulfmeier, Markus, Abbas Abdolmaleki, Roland Hafner, et al. 2020. “Compositional Transfer in Hierarchical Reinforcement Learning.” *Proceedings of Robotics: Science and Systems (RSS)*. <https://www.roboticsproceedings.org/rss16/p054.html>.

Xiao, Lin. 2022. “On the Convergence Rates of Policy Gradient Methods.” *Journal of Machine Learning Research* 23 (282): 1–36. <https://arxiv.org/abs/2201.07443>.

Xiao, Wenyi, Zechuan Wang, Leilei Gan, et al. 2026. “A Survey of Direct Preference Optimization: Datasets, Theories, Variants, and Applications.” *IEEE Transactions on Pattern Analysis and Machine Intelligence* 48 (10): 13079–98. <https://doi.org/10.1109/TPAMI.2026.3704314>.

Xue, Shuchen, Chongjian Ge, Shilong Zhang, Yichen Li, and Zhi-Ming Ma. 2026. “Advantage Weighted Matching: Aligning RL with Pretraining in Diffusion Models.” *Proceedings of the 43rd International Conference on Machine Learning (ICML)*. <https://icml.cc/virtual/2026/poster/61737>.

Yang, Yiqin, Xiaoteng Ma, Chenghao Li, et al. 2021. “Believe What You See: Implicit Constraint Approach for Offline Multi-Agent Reinforcement Learning.” *Advances in Neural Information Processing Systems (NeurIPS)*. <https://arxiv.org/abs/2106.03400>.

Yao, Jiarui, Yifan Hao, Hanning Zhang, et al. 2025. “Optimizing Chain-of-Thought Reasoners via Gradient Variance Minimization in Rejection Sampling and RL.” *Advances in Neural Information Processing Systems (NeurIPS)* 38. <https://openreview.net/forum?id=tA0l08qS5N>.

Yuan, Zheng, Hongyi Yuan, Chengpeng Li, et al. 2023. *Scaling Relationship on Learning Mathematical Reasoning with Large Language Models*. <https://arxiv.org/abs/2308.01825>.

Zelikman, Eric, Yuhuai Wu, Jesse Mu, and Noah D. Goodman. 2022. “STaR: Bootstrapping Reasoning with Reasoning.” *Advances in Neural Information Processing Systems (NeurIPS)* 35. <https://proceedings.neurips.cc/paper_files/paper/2022/hash/639a9a172c044fbb64175b5fad42e9a5-Abstract-Conference.html>.

Zhang, Jinouwen, Rongkun Xue, Yazhe Niu, et al. 2024. *Revisiting Generative Policies: A Simpler Reinforcement Learning Algorithmic Perspective*. <https://arxiv.org/abs/2412.01245>.

Zhang, Shiyuan, Weitong Zhang, and Quanquan Gu. 2025. “Energy-Weighted Flow Matching for Offline Reinforcement Learning.” *International Conference on Learning Representations (ICLR)*. <https://arxiv.org/abs/2503.04975>.

Ziebart, Brian D. 2010. “Modeling Purposeful Adaptive Behavior with the Principle of Maximum Causal Entropy.” PhD thesis, Carnegie Mellon University.

Ziegler, Daniel M., Nisan Stiennon, Jeffrey Wu, et al. 2019. *Fine-Tuning Language Models from Human Preferences*. <https://arxiv.org/abs/1909.08593>.

## Contents of the Appendix

- A Notation

- B Surveyed Methods

- C Empirical sweeps and ablations for canonical EM control tasks

  - C.1 Setup

  - C.2 E-step temperature and KL budget

  - C.3 Advantage standardization

  - C.4 Advantage estimation

  - C.5 Top-k advantage filter

  - C.6 Anchor sync period

  - C.7 Reference: PPO and wall-clock cost

  - C.8 Learning curves

- D Monotonic Improvement and Convergence

  - D.1 Monotonic-Improvement Guarantees

  - D.2 Quantitative ascent and the proof of monotonic improvement

  - D.3 Shared lemmas for verifying admissibility

  - D.4 Tiered conditions and convergence rates

  - D.5 Improvement of the return when the signal is re-estimated

  - D.6 Which result applies to which family

## A Notation

Table 2 documents the main notation used in the survey. A symbol keeps one role throughout, apart from the second roles given in its row of the table, such as $\sigma$ with a subscript for a standard deviation and the $\lambda$ of TD($\lambda$). Where a surveyed paper writes a quantity with another symbol, Table 3 gives the translation, keeping the original papers easy to check.

The loop figures and their method cards follow one color code, repeated in the braces of Equations (4) and (5). Teal marks the anchor policy $\pi_k$, violet the advantage tilt and orange the *M-step* projection. The figures draw the *E-step* in blue and the *M-step* in the same orange, and the tray under the method cards of a figure takes the color of the step that its family modifies.

**Table 2.** Notation used throughout the survey, listed in order of appearance.

|  |  |
|:---|:---|
| $\mathcal{S},\ \mathcal{A}$ | State space and action space. |
| $P(s'\mid s,a)$ | Transition kernel, probability of next state $s'$ given $(s,a)$. |
| $r(s,a)$ | Reward function. |
| $\gamma\in[0,1]$ | Discount factor ($\gamma<1$ infinite-horizon, $\gamma=1$ finite or episodic). |
| $\rho_0$ | Initial-state distribution. |
| $(\mathcal{S},\mathcal{A},P,r,\gamma,\rho_0)$ | The MDP tuple. |
| $\pi,\ \pi(a\mid s)$ | Policy, a stationary distribution over actions given a state, sometimes specialized by a subscript (e.g. the parametric $\pi_\theta$, the reference $\pi_{\mathrm{ref}}$, the iterate (anchor) $\pi_k$ at optimization step $k$, equal to $\pi_{\theta_k}$ when the anchor is the parametric iterate, or the high- and low-level components $\pi_H,\pi_L$ of a hierarchical policy). |
| $\tau=(s_0,a_0,s_1,\dots)$ | Trajectory. |
| $p_\pi(\tau)$ | Trajectory distribution induced by $\pi$. |
| $R(\tau)$ | Return of a trajectory, $\sum_{t}\gamma^t r(s_t,a_t)$. |
| $V^\pi(s)$ | State-value function, estimated in some methods by a learned baseline $V_\psi$. |
| $Q^\pi(s,a)$ | Action-value function, estimated in some methods by a learned off-policy critic $Q^{\pi_k}$. |
| $A^\pi(s,a)$ | Advantage function $Q^\pi(s,a)-V^\pi(s)$, appearing in standardized, sample-baseline, and temporal-difference forms across methods. |
| $J(\pi)$ | Expected-return objective $\mathbb{E}_{\tau\sim p_\pi}[R(\tau)]$, sometimes specialized by a subscript (e.g. the RLHF objective $J_{\mathrm{RLHF}}$ or the DAR objective $J_{\mathrm{DAR}}$). More generally an objective to be maximized, such as RWR’s transformed objective $J_U$, the subgroup objective $J_r$, or the *M-step* objective $J_k$. |
| $d^\pi(s)$ | Discounted state-visitation distribution $(1-\gamma)\sum_{t}\gamma^t\Pr_{p_\pi}(s_t=s)$. |
| $\theta$ | Policy (or model) parameters. |
| $\nabla_\theta J(\pi_\theta)$ | Policy gradient. |
| $\nabla_\theta\log\pi_\theta(a\mid s)$ | Score function of the policy. |
| $w_\theta(a\mid s)$ | Importance ratio $\pi_\theta/\pi_{\mathrm{old}}$ for off-policy reuse. |
| $\mathcal{L}$ | Loss or surrogate objective, sometimes specialized by a subscript or argument (e.g. the PPO clipped-ratio surrogate $\mathcal{L}_{\mathrm{PPO}}$ or the reward-model negative log-likelihood $\mathcal{L}(\phi)$). |
| $x\sim\mathcal{D}$ | Prompt drawn from the data (prompt) distribution $\mathcal{D}$. |
| $y_t\in\mathcal{V}$ | Token at step $t$ drawn from vocabulary $\mathcal{V}$. |
| $\mathcal{D}$ | Data set or prompt distribution, sometimes specialized by a subscript (e.g. the preference set $\mathcal{D}_{\mathrm{pref}}$ or the accepted and rejected subsets $\mathcal{D}_a,\mathcal{D}_r$). |
| $y_{<t}$ | Tokens generated before step $t$. |
| $(x,y_{<t})$ | State at step $t$, the prompt plus generated prefix. |
| $y$ | Response or completion, a full token sequence treated as one action, whose extracted answer is written $\hat y$ or $\operatorname{answer}(y)$. |
| $T$ | Terminal step (sequence length). |
| $r(x,y)$ | Sequence-level (outcome) reward. |
| $\pi_\theta(y\mid x)$ | Autoregressive policy, $\prod_{t}\pi_\theta(y_t\mid x,y_{<t})$. |
| $r_\phi$ | Learned reward (preference) model with parameters $\phi$, including per-subgroup variants $r_{\phi_o}$. |
| $\phi$ | Reward-model parameters. |
| $\alpha$ | Temperature of the *E-step* tilt, fixed or dual-adapted, including a KL coefficient that sets it (the RLHF KL-penalty strength is one, since $\pi^\star\propto\pi_{\mathrm{ref}}e^{r/\alpha}$). Subscripts mark indices or components: $\alpha_k$ per iteration, $\alpha_j$ per objective, $\alpha_{\mathrm{ref}},\alpha_{\mathrm{iter}}$ for DAR’s two anchors with $\alpha=\alpha_{\mathrm{ref}}+\alpha_{\mathrm{iter}}$, $\alpha_N$ for MCTS-RPO’s visit-count schedule, $\alpha_\omega$ for VIREL’s residual-coupled temperature, and $\alpha'$ for LAWER’s standardized tilt. |
| $D_{\mathrm{KL}}(p\,\|\,q)$ | Kullback–Leibler divergence, the KL regularizer used throughout the *E-step* and *M-step*, sometimes split into mean-only and covariance-only terms $D_{\mathrm{KL}}^m,D_{\mathrm{KL}}^\Sigma$. |
| $D_{\mathrm{TV}}$ | Total-variation distance, $\tfrac12\sum_a|\pi'(a\mid s)-\pi(a\mid s)|$. |
| $y^+,\ y^-$ | Preferred and dis-preferred response. |
| $\sigma(u)$ | Logistic link $1/(1+e^{-u})$ of the Bradley–Terry model. With a subscript, $\sigma_A,\sigma_g,\sigma_n$ denote a standard deviation or noise level. |
| $z$ | Latent variable (action, completion, trace, rationale, or trajectory by method). |
| $p_\theta(x,z)$ | Joint model over observation $x$ and latent $z$. |
| $q,\ q(z)$ | Auxiliary (variational) distribution over the latent in the *E-step*, sometimes specialized to mark a specific target. |
| $\mathrm{ELBO}(q,\theta)$ | Evidence lower bound on $\log p_\theta(x)$, written $\mathcal{J}(q,\pi)$ by some methods. |
| $\mathcal{H}(q)$ | Entropy of $q$. |
| $p_\theta(z\mid x)$ | Posterior over the latent. |
| $k$ | EM iteration index. The convergence analysis runs for $k_{\max}$ iterations. |
| $Z,\ Z(s),\ Z(x)$ | Normalizer (partition function) of a tilted target. |
| $\mathcal{O}\in\{0,1\}$ | Binary optimality variable for control-as-inference. |
| $O(\cdot)$ | Asymptotic order of a convergence rate, distinct from the optimality variable $\mathcal{O}$. |
| $\mu,\ \mu(a\mid s)$ | Sampling or behavior policy that generated the buffer or dataset, or its state-action distribution $\mu(s,a)$. |
| $\varepsilon$ | KL budget (trust-region radius) bounding the per-step move, subscripted by step ($\varepsilon_E$ for the *E-step*, $\varepsilon_M$ for the *M-step*), including decoupled mean and covariance budgets $\varepsilon_m,\varepsilon_\Sigma$, per-objective budgets $\varepsilon_j$, SPU’s per-state budget $\varepsilon_s$, and the clip half-width $\varepsilon_{\mathrm{clip}}$ of PPO and Muesli. |
| $\eta$ | Gradient step size in the convergence analysis, with decreasing schedule $\eta_k$ (Appendix D). |
| $\beta$ | Coefficient of a KL term in the *M-step*, fixed or dual-adapted (PMPO’s forced reference KL, V-MPO’s trust-region multiplier, and the decoupled multipliers $\beta_m,\beta_\Sigma$). |
| $y^{\mathrm{gt}},\ a^{\mathrm{gt}}$ | Ground-truth (gold) answer, the supervised target. |
| $\lambda$ | Weight on a loss term (Muesli’s distillation weight, PMPO’s mixing weight, TRICE’s control-variate weight, and the ELBO weights $\lambda(n)$). TD($\lambda$) and the $\lambda$-return keep their standard meaning. |
| $N,\ K$ | Number of completions or candidates sampled per prompt, and the best-of-$N$ or simulation budget. MCTS visit counts are $N(s,a)$, and GVM-RAFT’s per-prompt budgets are $N_i$. |
| $c$ | Sufficient-ascent constant of the convergence analysis (Appendix D). |
| $\mathbf{1}[\cdot]$ | Indicator function (e.g. the self-training correctness gate $\mathbf{1}[\hat y=y^{\mathrm{gt}}]$). |
| $\kappa$ | Reward-acceptance threshold in filtering methods. |
| $\nu$ | Lagrange multiplier of a normalization constraint (RWR’s variational weight, the MCTS-RPO target). |
| $\xi,\ \xi_\theta$ | Standard Gaussian noise (PoWER’s parameter perturbations $\xi_t$, the diffusion forward process) and the noise-prediction network. |
| $n,\ \sigma_n$ | Denoising or flow time index, and the noise level of the variance-preserving forward process. |
| $\chi$ | Expectile level of IQL’s value loss. |
| $\ell$ | Label-smoothing parameter of $f$-PO. |
| $\gamma_M,\ \zeta_N,\ \zeta_{\mathbb{B}}$ | Contraction modulus of the EM-PO operator $M$, its finite-sample error radius, and the radius of the neighborhood $\mathbb{B}$ on which it contracts, in a policy metric $\operatorname{dist}$ (Appendix D). |
| $m,\ m_\theta(s)$ | Mean, of a Gaussian policy ($m_\theta, m_k$) or of a local advantage ($m_A$). |
| $\varphi(s)$ | State features. |
| $U_\alpha$ | RWR’s exponential utility of the reward. |
| $\mathcal{U}$ | Uniform distribution. |
| $o$ | Mixture-component index (RHPO’s options, MaxMin-RLHF’s user subgroups). |
| $h$ | Monotone weight transform ($h(A)$ in CRR, $h(r)$ in ReST$^{\mathrm{EM}}$). |
| $f$ | Generator of an $f$-divergence. |
| $r_\theta$ | Implicit reward, the scaled log-ratio $\alpha\log(\pi_\theta/\pi_{\mathrm{ref}})$. |
| $A_V$ | REPS’s Bellman-error advantage $r+\mathbb{E}_{s'}[V(s')]-V(s)$ under a feature-linear value $V$. |
| $\tilde\pi_k$ | LPO’s anchor, the pre-update policy renormalized over the sampled candidates by its likelihood ratio to the behavior policy. |
| $\mathcal{T}^\pi$ | Bellman operator of $\pi$. |
| $\mathcal{E},\ \mathcal{E}_\psi$ | Energy of a Boltzmann target ($\mathcal{E}=-Q$), and a learned energy network. |
| $\psi,\ \omega$ | Parameters of a learned value, critic, or energy function. |
| $S_k$ | Per-iteration signal of the generic *E-step* (a reward, an advantage, or a Bellman error). |
| $\Omega_k,\ \Psi_k$ | *E-step* regularizer and *M-step* trust-region penalty of the generic loop. |
| $\Phi,\ \bar\Phi$ | Free energy of the loop with a fixed signal, and its maximum over $q$, the evidence (Appendix D.1). |
| $\Gamma_k(s)$ | Gain of the *E-step* in the estimated advantage at state $s$ (Proposition D.18). |
| $g_k,\ \hat g,\ G_k$ | Stochastic ascent direction, gradient estimate, and *M-step* stationarity measure. |
| $C$ | Additive constant, such as that of the ELBO. |
| $\delta$ | Confidence level of a high-probability bound. |
| Idioms | Top-$k$, $n$-step, TD($\lambda$), the $\lambda$-return, and best-of-$N$ keep their standard meaning. |

**Table 3.** Our notation mapped to the symbols used in the original papers.

| Here | Role | Also written in the sources as |
|:---|:---|:---|
| $\alpha$ | Temperature of the *E-step* tilt | $\eta$ (MPO, V-MPO, REPS, TPO), $\beta$ (AWR), $\lambda$ (SPU), $\lambda_N$ (MCTS-RPO), $\tau$ (RAML, LPO), $\beta_r$ (EXO), $\varepsilon_\omega$ (VIREL); the inverse $\beta=1/\alpha$ (GMPO, EFM, CEP, MARWIL); and the rate $\tau=1/\alpha$ of RWR’s utility |
| $\alpha_{\mathrm{ref}},\ \alpha_{\mathrm{iter}}$ | DAR’s KL weights on the reference and on the iterate | $\alpha,\ \beta$ (DAR) |
| $\beta$ | Coefficient of an *M-step* KL term | $\alpha$ (V-MPO), $\eta_\mu,\eta_\Sigma$ (decoupled MPO) |
| $\varepsilon_E,\ \varepsilon_M$ | *E-step* and *M-step* KL budgets | $\varepsilon$ (MPO, REPS), $\varepsilon_\eta,\ \varepsilon_\alpha$ (V-MPO), $\delta$ (SPU) |
| $\lambda$ | Weight on a loss term | $\alpha$ (PMPO’s mixing weight) |
| $\nu$ | Normalization multiplier | $\alpha$ (MCTS-RPO) |
| $\mu(s,a)$ | Data distribution | $q$ (REPS) |
| $\chi$ | Expectile level | $\tau$ (IQL) |
| $\xi,\ \xi_\theta$ | Gaussian noise, noise-prediction network | $\epsilon,\ \epsilon_\theta$ (diffusion models) |
| $\varepsilon_{\mathrm{clip}}$ | Clip half-width | $\epsilon$ (PPO), $c$ (Muesli) |
| $\ell$ | Label smoothing | $\epsilon$ ($f$-PO) |
| $N(s,a)$ | MCTS visit counts | $n(s,a)$ (MCTS-RPO) |
| $w_i$ | Self-normalized sample weights | $\psi_i$ (V-MPO) |
| $A_V$ | Bellman-error advantage | $\delta$ (REPS) |
| $r_\theta$ | Implicit reward | $f_\theta$ (EXO) |
| $U_\alpha$ | Exponential utility | $u_\tau$ (RWR) |
| $h$ | Monotone weight transform | $f$ (CRR) |
| $m,\ \varepsilon_m$ | Gaussian mean and its budget | $\mu,\ \varepsilon_\mu$ (MPO) |

## B Surveyed Methods

**Table 4.** The five families at a glance, followed by the methods we discuss but do not include. The second column gives the update of the canonical loop of Section 4 and how the other families depart from it, and the last names the results of Appendix D that apply, detailed in Table 15.

| **Family** | **Update** | **Methods** | **Applicable result** |
|:---|:---|:---|:---|
| Canonical EM (Section 4) | The reference loop: tilt $\pi_k$ or a behavior policy $\mu$ by $\exp(\hat A/\alpha)$, then project by forward-KL weighted MLE. Members differ in how they estimate $\hat A$ | RWR (Peters and Schaal 2007), LAWER (Neumann and Peters 2008), PoWER (Kober and Peters 2008), REPS (Peters et al. 2010), AC-REPS (Wirth et al. 2016), MPO (Abdolmaleki, Springenberg, Tassa, et al. 2018), Decoupled MPO (Abdolmaleki, Springenberg, Degrave, et al. 2018), RHPO (Wulfmeier et al. 2020), V-MPO (Song et al. 2020), MO-MPO/MO-V-MPO (Abdolmaleki et al. 2020), MoG-MPO (Shahriari et al. 2022), MARWIL (Wang et al. 2018), AWR (Peng et al. 2019), AWAC (Nair et al. 2020), QWR (Kozakowski et al. 2022), IQL (Kostrikov et al. 2022), ICQ (Yang et al. 2021) | Theorem D.2 for a fixed signal (RWR, PoWER). Proposition D.18 when the advantage is the anchor’s (MPO, V-MPO, AWR, MARWIL, IQL at $\chi=1/2$) |
| Exact-projection (Section 5.1) | The *E-step* target is reshaped, in the source, anchor or the function that weights the score. The forward-KL projection is kept | RAML (Norouzi et al. 2016), MCTS-RPO (Grill et al. 2020), CRR (Wang et al. 2020), DAR (He et al. 2025), LPO (Qu et al. 2026), TPO (Kaddour 2026) | Theorem D.2 for a fixed target (RAML). Proposition D.18 for MCTS-RPO, and on the sampled candidates for LPO and TPO |
| Zero-temperature (Section 5.2) | The tilt becomes an accept-or-reject gate, and the *M-step* is supervised fine-tuning (SFT) on the accepted samples: generate samples, keep those that pass the check, and train on the kept set | STaR (Zelikman et al. 2022), TRICE (Phan et al. 2023), RAFT (Dong et al. 2023), ReST$^{\mathrm{EM}}$ (Singh et al. 2024), REST-PG (Salemi et al. 2025), M-STaR (Liu et al. 2025), GVM-RAFT (Yao et al. 2025), FEM (Lee et al. 2025), EM-NeSy (Seibt et al. 2026) | Theorem D.2 with a fixed verifier. Proposition D.18 with $\gamma=0$ |
| Non-weighted-MLE (Section 5.3) | The projection is replaced by a reverse KL, an $f$-divergence, or a forward KL beside an added term | SPU (Vuong et al. 2019), SAC (Haarnoja, Zhou, Abbeel, et al. 2018), VIREL (Fellows et al. 2019), Muesli (Hessel et al. 2021), EXO (Ji et al. 2024), $f$-PO (Han et al. 2025), PMPO (Abdolmaleki et al. 2025) | Proposition D.18 for SPU and Muesli. None for the others |
| Matching-loss *M-step* (Section 5.4) | The policy is a diffusion or flow-matching model, and the projection is a weighted matching loss | QVPO (Ding et al. 2024), DRWR/DAWR (Ren et al. 2025), GMPO (Zhang et al. 2024), EFM/QIPO (Zhang et al. 2025) | Proposition D.18 through the target, with a fit error that the matching loss bounds for diffusion policies |
| Boundary cases (Section 5.3) | A PPO or GRPO step toward the target that the reference-KL term implies, plus a step that EM explains: EM over user subgroups, or the advantage-weighted matching gradient | MaxMin-RLHF (Chakraborty et al. 2024), AWM (Xue et al. 2026) | None |
| Not included | A policy-gradient step on the return, or a clipped-ratio surrogate of it, whose target is implicit in a KL term | PPO-based RLHF (Ziegler et al. 2019; Ouyang et al. 2022), DPPO (Ren et al. 2025) | — |
| Contrasts only | The policy-optimization step is removed | DPO (Rafailov et al. 2023) and most of its variants | — |

> **Figure 6.** The surveyed methods by publication year, one row per year, color-coded by family.
>
> The methods by year and family:
>
> - **2007**: Canonical: RWR (Peters and Schaal 2007)
>
> - **2008**: Canonical: PoWER (Kober and Peters 2008), LAWER (Neumann and Peters 2008)
>
> - **2010**: Canonical: REPS (Peters et al. 2010)
>
> - **2016**: Exact-projection: RAML (Norouzi et al. 2016); Canonical: AC-REPS (Wirth et al. 2016)
>
> - **2018**: Canonical: MPO (Abdolmaleki, Springenberg, Tassa, et al. 2018), Decoupled MPO (Abdolmaleki, Springenberg, Degrave, et al. 2018), MARWIL (Wang et al. 2018); Non-weighted-MLE: SAC (Haarnoja, Zhou, Abbeel, et al. 2018)
>
> - **2019**: Canonical: AWR (Peng et al. 2019), V-MPO (Song et al. 2020), AWAC (Nair et al. 2020), RHPO (Wulfmeier et al. 2020); Non-weighted-MLE: VIREL (Fellows et al. 2019), SPU (Vuong et al. 2019); Exact-projection: MCTS-RPO (Grill et al. 2020), CRR (Wang et al. 2020)
>
> - **2020**: Canonical: MO-MPO (Abdolmaleki et al. 2020), MO-V-MPO (Abdolmaleki et al. 2020)
>
> - **2021**: Non-weighted-MLE: Muesli (Hessel et al. 2021); Canonical: ICQ (Yang et al. 2021)
>
> - **2022**: Zero-temperature: STaR (Zelikman et al. 2022); Canonical: QWR (Kozakowski et al. 2022), MoG-MPO (Shahriari et al. 2022), IQL (Kostrikov et al. 2022)
>
> - **2023**: Zero-temperature: RAFT (Dong et al. 2023), TRICE (Phan et al. 2023)
>
> - **2024**: Zero-temperature: ReST$^{\mathrm{EM}}$ (Singh et al. 2024), M-STaR (Liu et al. 2025), REST-PG (Salemi et al. 2025), GVM-RAFT (Yao et al. 2025); Non-weighted-MLE: EXO (Ji et al. 2024), MaxMin-RLHF (Chakraborty et al. 2024), PMPO (Abdolmaleki et al. 2025); Matching-loss: QVPO (Ding et al. 2024), GMPO (Zhang et al. 2024); Exact-projection: DAR (He et al. 2025)
>
> - **2025**: Matching-loss: DRWR/DAWR (Ren et al. 2025), EFM/QIPO (Zhang et al. 2025); Non-weighted-MLE: $f$-PO (Han et al. 2025); Zero-temperature: FEM (Lee et al. 2025)
>
> - **2026**: Exact-projection: LPO (Qu et al. 2026), TPO (Kaddour 2026); Zero-temperature: EM-NeSy (Seibt et al. 2026); Non-weighted-MLE: AWM (Xue et al. 2026)

**Table 5.** The *E-step* and *M-step* instantiated by the surveyed methods, in the convention of Section 3. The *E-step* materializes the target the policy is fit to, and the *M-step* moves the parametric policy toward that target.

| **Method** | **Step** | **Update** |
|:---|:---|:---|
| *Canonical EM loop (continuous control and robotics)* |  |  |
| RWR (Peters and Schaal 2007) | *E-step* | $q^\star(a\mid s)\propto\mu(a\mid s)\,e^{r(s,a)/\alpha}$ — immediate-reward tilt of the sampling policy; $\alpha$ re-estimated every iteration as the reweighted mean cost. |
|  | *M-step* | $\pi_{k+1}=\arg\max_\pi\mathbb{E}_{s\sim d^{\mu},\,a\sim\mu}\big[e^{r/\alpha}\log\pi(a\mid s)\big]$ — forward-KL weighted MLE (reward-weighted regression). |
| PoWER (Kober and Peters 2008) | *E-step* | $q^\star(\tau)\propto p_\theta(\tau)\,R(\tau)$ — return-weighted (improper) trajectory distribution; exploration by Gaussian perturbation $\xi_t$ of the motor-primitive parameters. |
|  | *M-step* | $\theta_{k+1}=\theta_k+\langle\sum_t\xi_t\,Q^\pi\rangle_{w(\tau)}/Z$ — closed-form KL match to $q^\star$; importance-weighted reuse of past rollouts, small weights discarded. |
| LAWER (Neumann and Peters 2008) | *E-step* | $q^\star(a\mid s)\propto e^{\bar A(s,a)/\alpha'}$ on the stored state-action pairs — soft-greedy tilt by the locally standardized advantage of a fitted $Q$ (Equation (11)). |
|  | *M-step* | Advantage-weighted regression of $\hat V$ in place of FQI’s greedy maximization over continuous actions; the Gaussian policy is then fit with the same advantage weights, as in RWR. |
| REPS (Peters et al. 2010) | *E-step* | $q^\star(s,a)\propto \mu(s,a)\,e^{A_V(s,a)/\alpha}$, $A_V=r+\mathbb{E}_{s'}[V(s')]-V(s)$ — Bellman-error tilt of the data under a joint KL bound and a feature-matched stationarity constraint; $\alpha$ and $\omega$ from the convex dual. |
|  | *M-step* | $\pi_{k+1}(a\mid s)\propto\pi_k(a\mid s)\,e^{A_V(s,a)/\alpha}$ — closed-form per-state normalization (on-policy data). |
| AC-REPS (Wirth et al. 2016) | *E-step* | $q^\star(s,a)\propto \mu(s,a)\,e^{(Q(s,a)-V(s))/\alpha}$ — REPS bound with a learned-critic advantage; the reward inferred from pairwise trajectory preferences. |
|  | *M-step* | $\max_\theta\sum_i e^{(Q(s_i,a_i)-V(s_i))/\alpha}\log\pi_\theta(a_i\mid s_i)$ — weighted-ML fit of the parametric policy (a weighted sparse-GP in the original). |
| MPO (Abdolmaleki, Springenberg, Tassa, et al. 2018) | *E-step* | $q^\star(a\mid s)\propto\pi_k(a\mid s)\,e^{Q^{\pi_k}(s,a)/\alpha}$ — Retrace-estimated off-policy critic; $\alpha$ from the dual of a KL budget $\varepsilon_E$ (Equation (15)), over sampled actions. |
|  | *M-step* | $\min_\theta D_{\mathrm{KL}}(q^\star\,\|\,\pi_\theta)$ s.t. $D_{\mathrm{KL}}(\pi_k\,\|\,\pi_\theta)<\varepsilon_M$ — weighted MLE under a trust region, a per-iteration MAP estimate. |
| Decoupled MPO (Abdolmaleki, Springenberg, Degrave, et al. 2018) | *E-step* | $q^\star\propto\pi_k\,e^{Q/\alpha}$ — MPO’s tilt as the local improvement step of a modular policy-evaluation / *E-step* / *M-step* scheme. |
|  | *M-step* | $\min_\theta D_{\mathrm{KL}}(q^\star\,\|\,\pi_\theta)$ s.t. $D_{\mathrm{KL}}^{m}\le\varepsilon_m$, $D_{\mathrm{KL}}^{\Sigma}\le\varepsilon_\Sigma$ — separate mean and covariance budgets with their own dual variables. |
| RHPO (Wulfmeier et al. 2020) | *E-step* | $q_{k+1}(a\mid s,i)\propto\pi_k(a\mid s,i)\,e^{\hat Q(s,a,i)/\alpha}$, $\pi_\theta=\sum_o\pi_H(o\mid s)\,\pi_L(a\mid s,o)$ — per-task Q tilt of a mixture-of-experts policy on shared off-policy data. |
|  | *M-step* | $\min_\theta D_{\mathrm{KL}}(q_{k+1}\,\|\,\pi_\theta)$ s.t. separate budgets on the gating KL and on the component-averaged low-level means and covariances — decoupled hierarchical trust region. |
| V-MPO (Song et al. 2020) | *E-step* | $q^\star\propto\pi_k\,e^{A/\alpha}$ on the top-half-advantage set — $n$-step advantages against a learned state-value baseline; $\alpha$ from the top-half dual. |
|  | *M-step* | $\min_\theta-\sum_iw_i\log\pi_\theta(a_i\mid s_i)$, $w_i=e^{A_i/\alpha}/\sum_j e^{A_j/\alpha}$, s.t. $D_{\mathrm{KL}}(\pi_k\,\|\,\pi_\theta)\le\varepsilon_M$ — stop-gradient dual (Equation (18)), evaluated on the full batch. |
| MO-MPO (Abdolmaleki et al. 2020) | *E-step* | $q^{(j)}\propto\pi\,e^{Q_j/\alpha_j}$, one per objective $j$ — per-objective duals against KL budgets $\varepsilon_j$, whose relative magnitudes encode preferences. |
|  | *M-step* | $\min_\theta\sum_j D_{\mathrm{KL}}(q^{(j)}\,\|\,\pi_\theta)$ s.t. a trust region — one policy distilled from all per-objective targets. |
| MO-V-MPO (Abdolmaleki et al. 2020) | *E-step* | $q^{(j)}\propto\pi\,e^{A_j/\alpha_j}$ — per-objective $n$-step advantages against learned baselines, with per-objective KL constraints. |
|  | *M-step* | $\min_\theta\sum_j D_{\mathrm{KL}}(q^{(j)}\,\|\,\pi_\theta)$ — V-MPO’s forward-KL distillation of the per-objective targets. |
| MoG-MPO (Shahriari et al. 2022) | *E-step* | $q^\star\propto\pi_k\,e^{Q/\alpha}$, $Q(s,a)=\mathbb{E}[R(s,a)]$ — MPO’s tilt with the mean of a Gaussian-mixture return distribution. |
|  | *M-step* | $\min_\theta D_{\mathrm{KL}}(q^\star\,\|\,\pi_\theta)$, as MPO — the change lives in policy evaluation, the mixture fit by sample-based cross-entropy to target-network return draws. |
| MARWIL (Wang et al. 2018) | *E-step* | $q^\star(a\mid s)\propto\mu(a\mid s)\,e^{A^\mu(s,a)/\alpha}$, $A^\mu$ a single-path return minus a learned value, normalized by a moving average of its magnitude — tilt of an unknown behavior policy, uniformly as good as $\mu$. |
|  | *M-step* | $\max_\theta\mathbb{E}_{(s,a)\sim\mathcal{D}}\big[e^{A^\mu/\alpha}\log\pi_\theta(a\mid s)\big]$ — weighted MLE without behavior probabilities or importance sampling; the improvement of the fitted $\pi_\theta$ is lower-bounded (Appendix D). |
| AWR (Peng et al. 2019) | *E-step* | $q^\star(a\mid s)\propto\mu_k(a\mid s)\,e^{A^{\mu_k}(s,a)/\alpha}$ — replay-mixture tilt; TD($\lambda$) advantage against a buffer-fit value baseline. |
|  | *M-step* | $\max_\theta\mathbb{E}_{\mathcal{D}}\big[e^{A/\alpha}\log\pi_\theta(a\mid s)\big]$ — weighted MLE; one value and one policy regression per iteration. |
| AWAC (Nair et al. 2020) | *E-step* | $q^\star\propto\mu\,e^{A^{\pi_k}/\alpha}$ at fixed $\alpha$ — advantage from an off-policy TD-learned critic; no estimated behavior policy. |
|  | *M-step* | $\max_\theta\mathbb{E}_{(s,a)\sim\mathcal{D}}\big[e^{A^{\pi_k}/\alpha}\log\pi_\theta(a\mid s)\big]$ — weighted MLE, implicitly constrained to the data; offline pre-training, online fine-tuning. |
| QWR (Kozakowski et al. 2022) | *E-step* | $q^\star\propto\mu\,e^{(Q^\mu-\hat V^\mu)/\alpha}$, $\hat V^\mu(s)=\mathbb{E}_{a\sim\mu(\cdot\mid s)}[Q^\mu(s,a)]$ — counterfactual baseline averaged over several sampled actions per state. |
|  | *M-step* | $\max_\theta\mathbb{E}\big[e^{(Q^\mu-\hat V^\mu)/\alpha}\log\pi_\theta(a\mid s)\big]$ — forward-KL weighted MLE over the sampled actions. |
| IQL (Kostrikov et al. 2022) | *E-step* | $q^\star\propto\mu\,e^{A/\alpha}$, $A=Q_{\hat\theta}-V_\psi$ with $V_\psi$ fit by the expectile loss of Equation (19) — in-sample value, no off-support query. |
|  | *M-step* | $\max_\theta\mathbb{E}_{(s,a)\sim\mathcal{D}}\big[e^{A/\alpha}\log\pi_\theta(a\mid s)\big]$ — AWR’s projection (advantage-weighted behavioral cloning). |
| ICQ (Yang et al. 2021) | *E-step* | $w(s,a)=\tfrac{1}{Z(s)}\,e^{Q(s,a)/\alpha}$, $Z(s)$ over in-sample actions — the reweighting forms the next-state value in the Bellman target. |
|  | *M-step* | $\max_\theta\mathbb{E}_{(s,a)\sim\mathcal{D}}\big[\tfrac{1}{Z(s)}e^{Q/\alpha}\log\pi_\theta(a\mid s)\big]$ — per-agent, with mixer-network value-decomposition weights inside the exponent, in the multi-agent case. |
| *Exact-projection variants* |  |  |
| RAML (Norouzi et al. 2016) | *E-step* | $q(y\mid y^{\mathrm{gt}})=\tfrac{1}{Z(y^{\mathrm{gt}})}\,e^{r(y,y^{\mathrm{gt}})/\alpha}$ — label-built target at fixed $\alpha$, independent of the policy. |
|  | *M-step* | $\min_\theta D_{\mathrm{KL}}(q\,\|\,p_\theta)$ — MLE on samples drawn from $q$ around $y^{\mathrm{gt}}$; plain MLE on $y^{\mathrm{gt}}$ as $\alpha\to0$. |
| MCTS-RPO (Grill et al. 2020) | *E-step* | $\bar q(a\mid s)=\alpha_N\,\pi_k(a\mid s)/(\nu-Q(s,a))$ — reversed-argument KL toward the network prior; $\alpha_N$ decays with the simulation budget, replacing the PUCT visit counts, which approach $\bar q$ asymptotically. |
|  | *M-step* | $\min_\theta D_{\mathrm{KL}}(\bar q\,\|\,\pi_\theta)$ — distillation of the closed-form target in place of visit-count targets. |
| CRR (Wang et al. 2020) | *E-step* | $q^\star\propto\mu\,e^{A/\alpha}$ or $q^\star\propto\mu\,\mathbf{1}[A>0]$ — dataset-anchored tilt; $A$ from a distributional critic against an $N$-sample baseline, the advantage of the current policy. Placed here by the binary weight, as the exponential one is the update of AWAC and IQL. |
|  | *M-step* | $\max_\theta\mathbb{E}_{(s,a)\sim\mathcal{D}}[h(A)\log\pi_\theta(a\mid s)]$ — weighted MLE on buffer actions; the binary $h$ reduces to cloning the positive-advantage subset. |
| DAR (He et al. 2025) | *E-step* | $q^\star\propto\pi_{\mathrm{ref}}^{\alpha_{\mathrm{ref}}/\alpha}\,\pi_k^{\alpha_{\mathrm{iter}}/\alpha}\,e^{A/\alpha}$, $\alpha=\alpha_{\mathrm{ref}}+\alpha_{\mathrm{iter}}$ — doubly-anchored geometric mixture; group-mean-baselined, batch-standardized advantage. |
|  | *M-step* | $\max_\theta\mathbb{E}_{y\sim\pi_k}[w\log\pi_\theta(y\mid x)]$, $w=\min\big((\pi_{\mathrm{ref}}/\pi_k)^{\alpha_{\mathrm{ref}}/\alpha}e^{A/\alpha},\,w_{\mathrm{clip}}\big)$ — clipped weighted SFT. |
| LPO (Qu et al. 2026) | *E-step* | $w^\star_i\propto \tilde\pi_{k,i}\,e^{R_i/\alpha}$ on the $K$-candidate simplex, $\tilde\pi_{k,i}\propto\pi_k(y_i\mid x)/\pi_b(y_i\mid x)$ the renormalized pre-update policy — the Boltzmann tilt restricted to sampled responses. |
|  | *M-step* | $\min_\theta D(\tilde\pi_\theta\,\|\,w^\star)$ for a chosen divergence — forward-KL is Equation (5); the reverse-KL form is mode-seeking (Section 5.3). |
| TPO (Kaddour 2026) | *E-step* | $q_i\propto\pi_k(y_i\mid x)\,e^{u_i/\alpha}$ on the $K$-candidate simplex, $u_i$ the reward standardized within the group — LPO’s tilt with $\pi_k$ renormalized over the candidates as anchor in place of $\tilde\pi_k$. |
|  | *M-step* | $\min_\theta D_{\mathrm{KL}}(q\,\|\,\pi_\theta)$ with $\pi_\theta$ renormalized over the candidates — cross-entropy, LPO’s forward-KL form, with zero gradient once $\pi_\theta$ matches $q$. |
| *Zero-temperature EM (self-training)* |  |  |
| TRICE (Phan et al. 2023) | *E-step* | $q=p_\theta(z\mid y,x)$, approached by a persistent per-example MCMC chain with proposals $\tilde z\sim p_\theta(z\mid x)$ accepted iff correct — correct rationales recycled across iterations. |
|  | *M-step* | $\hat g-b=p(y\mid z',x)\,\nabla_\theta\log p_\theta(z'\mid x)-\lambda\,\nabla_\theta\log p_\theta(\tilde z\mid x)$ — a gradient step with a leave-one-out control variate, unbiased by the score identity. |
| STaR (Zelikman et al. 2022) | *E-step* | $\hat q\propto\pi_k\,\mathbf{1}[\mathrm{answer}(y)=a^{\mathrm{gt}}]$ — greedy decoding; unsolved problems receive an answer-conditioned rationalized trace. |
|  | *M-step* | $\max_\theta\mathbb{E}_{\hat q}[\log\pi_\theta(y\mid x)]$ — SFT restarted from the base pretrained model every round. |
| ReST$^{\mathrm{EM}}$ (Singh et al. 2024) | *E-step* | $\hat q\propto\pi_k\,\mathbf{1}[\mathrm{correct}]$ — temperature sampling, no rationalization. |
|  | *M-step* | $\theta_{k+1}=\arg\max_\theta\mathbb{E}_x\,\mathbb{E}_{y\sim q_{k+1}}[\log\pi_\theta(y\mid x)]$ — SFT of the base pretrained model afresh every round (a reward-weighted log-likelihood for graded $h(r)$). |
| REST-PG (Salemi et al. 2025) | *E-step* | $\hat q\propto\pi_k\,\mathbf{1}[\mathcal{R}(x,y,\hat y)\ge\kappa]$, capped per prompt — an LLM judge scores the response against the user’s reference text; every sample carries a reasoning path over the profile. |
|  | *M-step* | $\max_\theta\mathbb{E}\big[\mathcal{R}(x,y,\hat y)\log\pi_\theta(\hat y\mid x)\big]$ — judge-reward-weighted SFT. |
| M-STaR (Liu et al. 2025) | *E-step* | $\hat q\propto\pi_k\,\mathbf{1}[\mathrm{answer}(y)=a^{\mathrm{gt}}]$, kept to the top-$K$ by the minimum step-level PRM score — a rerank inside the correctness gate. |
|  | *M-step* | $\max_\theta\mathbb{E}_{\hat q}[\log\pi_\theta]$ — SFT; the iterate propagated by cold-start, warm-start, or continuous self-evolving. |
| RAFT (Dong et al. 2023) | *E-step* | $\hat q=\mathbf{1}[y=y_{i^\star}]$, $i^\star=\arg\max_{i\le K}r(x,y_i)$, $y_{1:K}\sim\pi_k$ at a sampling temperature — per-prompt best-of-$K$. |
|  | *M-step* | $\max_\theta\sum_{\mathcal{B}}\log\pi_\theta(y\mid x)$ — SFT on the kept set, decoupled from generation. |
| GVM-RAFT (Yao et al. 2025) | *E-step* | Keep correct responses under per-prompt budgets $N_i\propto \|g_i\|/\sqrt{p_i}$ (regularized) — allocation by monitored acceptance rate $p_i$ and gradient norm $\|g_i\|$, minimizing gradient variance under a compute budget. |
|  | *M-step* | RAFT’s SFT, unchanged. |
| FEM (Lee et al. 2025) | *E-step* | $\hat q\approx p(z\mid x,a^{\mathrm{gt}})$ — the exact rationale posterior, approximated by budgeted rejection sampling, STaR generate-and-filter, or prompt posterior sampling. |
|  | *M-step* | $\max_\theta\mathbb{E}_{\hat q}[\log\pi_\theta]$ — SFT on the kept rationales; the family is separated by the proposal, not the projection. |
| EM-NeSy (Seibt et al. 2026) | *E-step* | $q(z)=p_{\theta_k}(z\mid x,a^{\mathrm{gt}})\propto p_{\theta_k}(z\mid x)\,p(a^{\mathrm{gt}}\mid z)$, the correctness gate for a deterministic symbolic program — exact belief propagation, or loopy belief propagation, rejection sampling, or MAP. |
|  | *M-step* | $\max_\theta\mathbb{E}_{q}[\log p_\theta(z\mid x)]$ over per-symbol marginals — cross-entropy, equal in gradient to the log-likelihood under exact inference. |
| *Non-weighted-MLE M-step* |  |  |
| SPU (Vuong et al. 2019) | *E-step* | $q^\star(a\mid s)\propto\pi_k(a\mid s)\,e^{A^{\pi_k}(s,a)/\alpha}$ — $\alpha$ a fixed, tuned hyperparameter, the multiplier of an aggregated KL trust region in the derivation. |
|  | *M-step* | $\min_\theta\tfrac1N\sum_i \mathbf{1}\big[D_{\mathrm{KL}}(\pi_\theta(\cdot\mid s_i)\,\|\,\pi_k(\cdot\mid s_i))\le\varepsilon_s\big]\,D_{\mathrm{KL}}\big(\pi_\theta(\cdot\mid s_i)\,\|\,q^\star(\cdot\mid s_i)\big)$ — reverse-KL supervised regression, dropping states over the per-state budget $\varepsilon_s$. |
| SAC (Haarnoja, Zhou, Abbeel, et al. 2018) | *E-step* | $q^\star(a\mid s)\propto e^{Q^{\pi_k}_{\mathrm{soft}}(s,a)/\alpha}$ — Boltzmann distribution of the soft action value, with no factor of $\pi_k$; $\alpha$ fixed or adjusted by a dual toward a target entropy. |
|  | *M-step* | $\min_\theta\mathbb{E}_s\big[D_{\mathrm{KL}}(\pi_\theta(\cdot\mid s)\,\|\,q^\star(\cdot\mid s))\big]$ — reverse KL by reparameterized stochastic gradients, needing no samples of the target. |
| VIREL (Fellows et al. 2019) | *E-step* | $p_\omega(a\mid s)\propto e^{\hat Q_\omega(s,a)/\alpha_\omega}$, $\alpha_\omega\propto\lVert \mathcal{T}^{\pi_\omega}\hat Q_\omega-\hat Q_\omega\rVert_2^2$ — residual-coupled temperature, supplied by policy evaluation (VIREL’s own “M-step”). |
|  | *M-step* | $\min_\theta D_{\mathrm{KL}}(\pi_\theta\,\|\,p_\omega)$ — mode-seeking reverse KL by entropy-regularized policy gradient, scaled by $\alpha_\omega$ (VIREL’s own “E-step”). |
| Muesli (Hessel et al. 2021) | *E-step* | $\pi_{\mathrm{CMPO}}(a\mid s)\propto\pi_{\mathrm{prior}}(a\mid s)\,e^{\mathrm{clip}(A,-\varepsilon_{\mathrm{clip}},\varepsilon_{\mathrm{clip}})}$ — one-step model-look-ahead advantage, standardized by a running deviation estimate; worst-case $D_{\mathrm{TV}}$ to the prior is $\tanh(\varepsilon_{\mathrm{clip}}/2)$. |
|  | *M-step* | $\mathcal{L}_{\mathrm{PG+CMPO}}=-\mathbb{E}_{a\sim\pi}[A(s,a)]+\lambda\,\mathrm{KL}(\pi_{\mathrm{CMPO}}\,\|\,\pi)$ — forward-KL distillation plus a clipped-importance policy-gradient term. |
| EXO (Ji et al. 2024) | *E-step* | $p_{r_\phi}(i\mid y_{1:K},x)=e^{r_\phi(x,y_i)/\alpha}\big/\sum_j e^{r_\phi(x,y_j)/\alpha}$ — empirical Boltzmann target over $K$ draws from the fixed SFT reference. |
|  | *M-step* | $\min_\theta\mathbb{E}\big[D_{\mathrm{KL}}(p_{r_\theta}\,\|\,p_{r_\phi})\big]$ — reverse, mode-seeking KL on the simplex. |
| $f$-PO (Han et al. 2025) | *E-step* | $\pi^\star\propto\pi_{\mathrm{ref}}\,e^{r/\alpha}$, implicit reward $r_\theta=\alpha\log(\pi_\theta/\pi_{\mathrm{ref}})$ — EXO’s tilted optimum. |
|  | *M-step* | $\mathcal{L}_{f\text{-PO}}$ of Equation (32) — an arbitrary $f$-divergence to the target over offline preference pairs, label-smoothed by $\ell$; specific $f$ recover DPO and EXO. |
| PMPO (Abdolmaleki et al. 2025) | *E-step* | $q^\star(y\mid x)\propto\pi_{\mathrm{ref}}(y\mid x)\,p(S\mid y,x)$ — success reweighting; the complementary event yields the unpaired rejected branch. |
|  | *M-step* | $\mathcal{J}_{ar}=\lambda\,\mathbb{E}_{\mathcal{D}_a}[\log\pi_\theta]-(1-\lambda)\,\mathbb{E}_{\mathcal{D}_r}[\log\pi_\theta]-\beta\,\mathbf{1}[\lambda<1]\,D_{\mathrm{KL}}(\pi_{\mathrm{ref}}\,\|\,\pi_\theta)$ — the reference KL forced by the reparameterization when the rejected branch is present; reference frozen or periodically refreshed. |
| MaxMin-RLHF (Chakraborty et al. 2024) | *E-step* | Boundary case. Implied target $q^\star\propto\pi_{\mathrm{ref}}\,e^{r_{\phi_{o_{\min}}}/\alpha}$, $o_{\min}=\arg\min_o J_{r_{\phi_o}}(\pi_k)$ — fixed-anchor target against the worst-off subgroup; the subgroup rewards come from an EM whose *E-step* hard-assigns users by Bradley–Terry likelihood. |
|  | *M-step* | A PPO update on $J_{r_{\phi_{o_{\min}}}}(\pi)-\alpha\,\mathbb{E}_x\big[D_{\mathrm{KL}}(\pi\,\|\,\pi_{\mathrm{ref}})\big]$ — the reward-learning EM’s *M-step* refits every $r_{\phi_o}$ by Bradley–Terry cross-entropy. |
| AWM (Xue et al. 2026) | *E-step* | Boundary case. Implied target $q^\star\propto\pi_{\mathrm{ref}}\,e^{A/\alpha}$, $A_i=\big(r(x,a^{(0)}_i)-\bar r(x)\big)/\mathrm{std}(r)$ — target implied by the reference-KL objective; signed group-relative advantage on current-policy samples per prompt $x$, $\pi_{\mathrm{ref}}$ the base model or an EMA of the policy. |
|  | *M-step* | A GRPO clipped-ratio update on $\mathbb{E}\big[\tfrac{\pi_\theta}{\pi_{\theta_{\mathrm{old}}}}A_i\big]-\alpha\,D_{\mathrm{KL}}(\pi_\theta\,\|\,\pi_{\mathrm{ref}})$ — ratio $\exp(-(\ell_\theta-\ell_{\theta_{\mathrm{old}}}))$ through the flow-matching ELBO, KL estimated in velocity space. |
| *Matching-loss *M-step* for generative policies* |  |  |
| QVPO (Ding et al. 2024) | *E-step* | $w(s,a)=\max\big(Q(s,a)-\bar V(s),\,0\big)$ (or a floored $Q$), $\bar V$ the mean of sampled $Q$ — non-negative Q-weight on current-policy samples, with the normalizer dropped. |
|  | *M-step* | $\min_\theta\mathbb{E}\big[w\,\mathcal{L}_{\mathrm{SM}}(\theta;a,s)\big]$ + an entropy term (a denoising loss on uniform action samples) — a variational bound for non-negative weights; efficient behavior policy at interaction time. |
| DRWR (Ren et al. 2025) | *E-step* | $w=\min\big(e^{R/\alpha},\,w_{\max}\big)$ — exponentiated reward-to-go on rollouts from the current policy, as in RWR. |
|  | *M-step* | $\min_\theta\mathbb{E}\big[w\,\mathcal{L}_{\mathrm{SM}}(\theta;a^{(0)},s)\big]$ — on a pre-trained diffusion policy. |
| DAWR (Ren et al. 2025) | *E-step* | $w=\min\big(e^{A/\alpha},\,w_{\max}\big)$ — TD($\lambda$) advantage from a learned critic, over replay transitions, as in AWR. |
|  | *M-step* | $\min_\theta\mathbb{E}\big[w\,\mathcal{L}_{\mathrm{SM}}(\theta;a^{(0)},s)\big]$. |
| GMPO (Zhang et al. 2024) | *E-step* | $q^\star(a\mid s)\propto\mu(a\mid s)\,e^{(Q-V)/\alpha}$ — implicit-Q-learning critic on the offline dataset. |
|  | *M-step* | $\min_\theta\mathbb{E}_{(s,a)\sim\mathcal{D}_\mu}\big[\tfrac{e^{(Q-V)/\alpha}}{Z(s)}\,\mathcal{L}_{\mathrm{match}}(\theta;a,s)\big]$ — score- and flow-matching instantiations (GMPG an offline reverse-KL policy-gradient counterpart). |
| EFM (Zhang et al. 2025) | *E-step* | $q(a)\propto p(a)\,e^{-\mathcal{E}(a)/\alpha}$, $\mathcal{E}=-Q$ in the RL setting. |
|  | *M-step* | $\min_\theta\mathbb{E}\big[\tfrac{e^{-\mathcal{E}(a^{(0)})/\alpha}}{\mathbb{E}[e^{-\mathcal{E}/\alpha}]}\,\mathcal{L}_{\mathrm{FM}}(\theta;a^{(0)},s)\big]$ — the population minimizer exactly recovers the velocity field of $q$, not an ELBO-surrogate bound. |
| QIPO (Zhang et al. 2025) | *E-step* | $\pi_{k+1}\propto\pi_k\,e^{Q/\alpha}$ — weights softmax-normalized over sampled support actions; the tilt compounds as the support set is periodically regenerated. |
|  | *M-step* | $\min_\theta\mathbb{E}\big[\mathrm{softmax}(Q/\alpha)\,\mathcal{L}_{\mathrm{match}}\big]$ — EFM’s energy-weighted update (flow or score), after a one-off Q-function fit. |

## C Empirical sweeps and ablations for canonical EM control tasks

We test five of the code-level optimizations of Section 6, namely the *E-step* temperature and KL budget, advantage standardization, advantage estimation, the top-$k$ advantage filter, and the anchor sync period. We run them on the two canonical EM methods for continuous control, MPO (Abdolmaleki, Springenberg, Tassa, et al. 2018) and V-MPO (Song et al. 2020), with PPO (Schulman et al. 2017) as a policy-gradient reference, implemented with the 37 implementation details of (Huang, Dossa, Raffin, et al. 2022). Every sweep changes one setting at a time from the method’s default configuration (Table 7), on three MuJoCo locomotion tasks under the protocol of Table 6. Most runs sweep the value of a setting. The rest are ablations that switch a component on or off or replace it, namely a fixed temperature in place of the learned dual, the exactly solved dual in place of a single gradient step, advantage standardization, V-MPO without the top-$k$ filter, and, for MPO, separate syncs of the anchor and the critic target and a policy optimizer without momentum. Figure 7 summarizes the sweeps, with the learning curves in Appendix C.8.

### C.1 Setup

Off-policy MPO learns a $Q$-critic with Retrace and forms the *E-step* target over $N$ actions sampled per state from the anchor $\pi_k$. V-MPO is on-policy. It learns a value baseline and forms the target over the top half of the batch ranked by advantage. Both set the temperature $\alpha$ by the dual of an *E-step* KL budget $\varepsilon_E$, and both project with decoupled mean and covariance trust regions $\varepsilon_m,\varepsilon_\Sigma$ centered on $\pi_k$, a target copy of the policy hard-synced periodically. We report the return of the deterministic policy (the mean action) on raw rewards at the full budget.

**Table 6.** Protocol of the sweeps and ablations.

|  | MPO | V-MPO | PPO (reference) |
|:---|:---|:---|:---|
| Method | off-policy EM, $Q$-critic | on-policy EM, value baseline | policy gradient |
| Tasks | HalfCheetah-v4, Walker2d-v4 and Humanoid-v4 (Gymnasium 1.3–1.4, MuJoCo 3.11–3.14) |  |  |
| Steps per run | $1$M, $3$M on Humanoid | $20$M | $1$M and $20$M |
| Seeds per setting | $3$ | $5$ | $3$ ($8$ on HalfCheetah at $1$M) |
| Evaluation | mean action on raw rewards, $5$ episodes at intervals of $1/200$ of the budget, reported at the full budget as mean $\pm$ standard deviation over seeds |  |  |
| Hardware per run | a GPU shared by several runs (H200, RTX 4090 or T4) | $1$–$2$ CPU cores | $1$ CPU core |

**Table 7.** Default configurations. Every sweep changes one of these settings.

|  | MPO | V-MPO | PPO |
|:---|:---|:---|:---|
| Data | replay of $10^6$ transitions, $10^4$ random warm-up steps, one update of $256$ samples per environment step | $8$ environments $\times$ $1024$ steps per batch ($8192$ samples), $8$ full-batch passes | $1$ environment $\times$ $2048$ steps, $10$ epochs of $32$ minibatches |
| Discount $\gamma$ | $0.99$ | $0.98$ | $0.99$ |
| Critic | $Q$-Retrace($\lambda=0.95$) on windows of $8$, next-state value from $20$ actions of $\pi_k$ | value regression on GAE($\lambda=0.92$) returns | GAE($\lambda=0.95$), clipped value loss |
| *E-step* | $N=20$ actions per state from $\pi_k$; $\alpha$ from the dual of $\varepsilon_E=0.1$ (Adam) | top-$k$ of the batch by advantage, $k=0.5$; $\alpha$ from the dual of $\varepsilon_E=0.05$, one SGD step per batch from $\alpha=1$ | – |
| *M-step* trust region | decoupled, $\varepsilon_m=10^{-3}$, $\varepsilon_\Sigma=10^{-6}$; $\beta_m,\beta_\Sigma$ by dual ascent (Adam) | decoupled, $\varepsilon_m=0.05$, $\varepsilon_\Sigma=5\times10^{-3}$; one SGD step on $\beta_m,\beta_\Sigma\in[0.01,10]$ per pass | ratio clip $\varepsilon_{\mathrm{clip}}=0.2$ |
| Anchor $\pi_k$ | target policy and target critic, hard-synced once per $200$ updates | target policy, which also collects the data, synced once per $5$ batches | the rollout policy |
| Learning rates | policy and critic $3\times10^{-4}$, duals $10^{-2}$ (Adam) | policy $2\times10^{-4}$, value $3\times10^{-4}$ (Adam, annealed to $0$); $\alpha$ $0.02$, $\beta$ $0.01$ (SGD) | $3\times10^{-4}$ (Adam, annealed to $0$) |
| Networks | policy $256$-$256$-$256$, critic $512$-$512$-$256$, LayerNorm and ELU; $\log\sigma\in[-5,2]$, initial $\sigma=0.5$ | separate policy and value $512$-$256$, tanh, orthogonal initialization; $\log\sigma\in[-3,1]$ | $64$-$64$ tanh; state-independent $\log\sigma$ |
| Normalization | observations (clip $5$) | observations (clip $10$); rewards by the running standard deviation of the return (clip $10$) | observations and rewards (clip $10$) |
| Gradient clip | $40$ | $5$ policy, $2$ $\log\sigma$ head, $1$ value | $0.5$ |

> **Figure 7.** The return of a setting at the full budget divided by the return of its method’s default on a task (solid line), with bars of one standard deviation over seeds, scaled. The dotted line marks zero return. Table 7 lists the defaults.

### C.2 E-step temperature and KL budget

Table 8 sweeps $\varepsilon_E$ for both methods. For V-MPO it also solves the temperature dual exactly on every batch, by bisection on $\log\alpha$, in place of the default single SGD step, and it fixes $\alpha$ outright. The default single step does not reach the dual’s optimum for $\varepsilon_E\le0.05$. Instead $\alpha$ decays almost linearly from the initial value, so that sweep mostly sets an annealing rate, while the exact dual meets the budget on every batch. For V-MPO under the single step, the budgets from $0.01$ to $0.1$ lie within one s.d. of one another, and the loosest ($\varepsilon_E=0.5$) is the weakest on all three tasks, by less than one s.d. on Walker2d. Under the exact dual it is the weakest on HalfCheetah and Humanoid, while on Walker2d the tightest budget ($0.01$) is. MPO shows the opposite trend, and the loosest budget is the best on all three tasks. A fixed $\alpha$ trains V-MPO between $0.3$ and $3$ and fails at $0.1$. For MPO a fixed $\alpha=1$ beats the learned dual on all three tasks, by a margin close to that of the loosest budget, while fixing $\alpha$ where the dual settles matches the learned dual on HalfCheetah, slightly exceeds it on Humanoid, and falls short of it on Walker2d.

**Table 8.** *E-step* temperature: the KL budget $\varepsilon_E$ under our default single SGD step of V-MPO on the dual and under an exactly solved dual, fixed temperatures, and MPO’s dual and fixed temperatures. MPO’s dual settles at $\alpha=3.7$, $4.94$ and $17.2$ on HalfCheetah, Walker2d and Humanoid. Return at the full budget (mean $\pm$ standard deviation over seeds), with $^\dagger$ marking the default and bold the highest mean per block.

| Setting | HalfCheetah |  | Walker2d |  | Humanoid |  |
|:---|:---|:---|:---|:---|:---|:---|
| *V-MPO, temperature dual with one SGD step per batch* |  |  |  |  |  |  |
| $\varepsilon_E=0.01$ | $2{,}218$ | $\pm28$ | $3{,}230$ | $\pm1{,}624$ | $\mathbf{8{,}463}$ | $\pm2{,}287$ |
| $\varepsilon_E=0.05^\dagger$ | $\mathbf{2{,}401}$ | $\pm414$ | $2{,}548$ | $\pm809$ | $8{,}282$ | $\pm1{,}725$ |
| $\varepsilon_E=0.1$ | $2{,}211$ | $\pm48$ | $\mathbf{3{,}244}$ | $\pm1{,}118$ | $6{,}849$ | $\pm3{,}206$ |
| $\varepsilon_E=0.5$ | $1{,}782$ | $\pm81$ | $2{,}139$ | $\pm1{,}209$ | $1{,}501$ | $\pm493$ |
| *V-MPO, temperature dual solved exactly per batch* |  |  |  |  |  |  |
| $\varepsilon_E=0.01$ | $2{,}220$ | $\pm51$ | $1{,}695$ | $\pm481$ | $9{,}028$ | $\pm1{,}924$ |
| $\varepsilon_E=0.05$ | $2{,}217$ | $\pm32$ | $3{,}039$ | $\pm944$ | $\mathbf{9{,}447}$ | $\pm1{,}438$ |
| $\varepsilon_E=0.1$ | $\mathbf{2{,}532}$ | $\pm763$ | $\mathbf{3{,}485}$ | $\pm1{,}192$ | $8{,}121$ | $\pm1{,}950$ |
| $\varepsilon_E=0.5$ | $2{,}158$ | $\pm420$ | $2{,}420$ | $\pm1{,}097$ | $1{,}227$ | $\pm444$ |
| *V-MPO, fixed temperature* |  |  |  |  |  |  |
| $\alpha=0.1$ | $483$ | $\pm1{,}306$ | $1{,}046$ | $\pm400$ | $519$ | $\pm153$ |
| $\alpha=0.3$ | $2{,}170$ | $\pm33$ | $2{,}328$ | $\pm721$ | $8{,}213$ | $\pm522$ |
| $\alpha=1$ | $2{,}191$ | $\pm53$ | $\mathbf{2{,}347}$ | $\pm971$ | $\mathbf{9{,}059}$ | $\pm1{,}186$ |
| $\alpha=3$ | $\mathbf{2{,}560}$ | $\pm752$ | $2{,}080$ | $\pm352$ | $7{,}142$ | $\pm2{,}582$ |
| *MPO, temperature dual* |  |  |  |  |  |  |
| $\varepsilon_E=0.01$ | $5{,}096$ | $\pm75$ | $2{,}205$ | $\pm1{,}830$ | $4{,}594$ | $\pm2{,}483$ |
| $\varepsilon_E=0.05$ | $7{,}075$ | $\pm11$ | $1{,}755$ | $\pm491$ | $7{,}865$ | $\pm338$ |
| $\varepsilon_E=0.1^\dagger$ | $7{,}990$ | $\pm88$ | $2{,}490$ | $\pm525$ | $7{,}853$ | $\pm245$ |
| $\varepsilon_E=0.5$ | $\mathbf{9{,}934}$ | $\pm141$ | $\mathbf{4{,}593}$ | $\pm330$ | $\mathbf{9{,}821}$ | $\pm441$ |
| *MPO, fixed temperature* |  |  |  |  |  |  |
| $\alpha=1$ | $\mathbf{10{,}309}$ | $\pm189$ | $\mathbf{4{,}868}$ | $\pm297$ | $\mathbf{9{,}601}$ | $\pm375$ |
| $\alpha$ at the dual’s plateau | $7{,}913$ | $\pm100$ | $1{,}680$ | $\pm296$ | $8{,}195$ | $\pm165$ |

### C.3 Advantage standardization

Before the *E-step* we $z$-score the advantages over the batch for V-MPO, as DAR does, and $Q$ over the $N$ samples per state for MPO, as the group-relative methods do (Table 9 and Figure 8). With a learned $\alpha$ this changes little for five of the six pairs of method and task, since the dual absorbs the scale. The exception is MPO on Walker2d, where the learned dual trails a fixed $\alpha=1$ and the top-$k$ filter by nearly half and $z$-scoring recovers part of that gap. With a fixed $\alpha$, $z$-scoring gives V-MPO the same best temperature on all three tasks ($\alpha=3$) but narrows the range that trains. V-MPO’s reward normalization already fixes the scale of the raw advantages, which train for $\alpha$ from $0.3$ to $3$, whereas the $z$-scored ones fail below $\alpha=1$. For MPO, $z$-scoring does not improve on raw $Q$ at $\alpha=1$.

**Table 9.** Advantage standardization, with the temperature learned or fixed. Return at the full budget (mean $\pm$ standard deviation over seeds), with $^\dagger$ marking the default and bold the highest mean per block.

| Setting | HalfCheetah |  | Walker2d |  | Humanoid |  |
|:---|:---|:---|:---|:---|:---|:---|
| *V-MPO, advantages raw or $z$-scored over the batch* |  |  |  |  |  |  |
| learned $\alpha$, raw | $2{,}401$ | $\pm414$ | $\mathbf{2{,}548}$ | $\pm809$ | $8{,}282$ | $\pm1{,}725$ |
| learned $\alpha$, $z$-scored | $2{,}136$ | $\pm17$ | $2{,}547$ | $\pm433$ | $\mathbf{9{,}100}$ | $\pm1{,}300$ |
| $\alpha=0.1$, raw | $483$ | $\pm1{,}306$ | $1{,}046$ | $\pm400$ | $519$ | $\pm153$ |
| $\alpha=0.1$, $z$-scored | $-81$ | $\pm254$ | $559$ | $\pm247$ | $293$ | $\pm32$ |
| $\alpha=0.3$, raw | $2{,}170$ | $\pm33$ | $2{,}328$ | $\pm721$ | $8{,}213$ | $\pm522$ |
| $\alpha=0.3$, $z$-scored | $-67$ | $\pm353$ | $276$ | $\pm136$ | $261$ | $\pm80$ |
| $\alpha=1$, raw | $2{,}191$ | $\pm53$ | $2{,}347$ | $\pm971$ | $9{,}059$ | $\pm1{,}186$ |
| $\alpha=1$, $z$-scored | $1{,}809$ | $\pm444$ | $1{,}404$ | $\pm679$ | $839$ | $\pm286$ |
| $\alpha=3$, raw | $\mathbf{2{,}560}$ | $\pm752$ | $2{,}080$ | $\pm352$ | $7{,}142$ | $\pm2{,}582$ |
| $\alpha=3$, $z$-scored | $2{,}201$ | $\pm27$ | $2{,}300$ | $\pm870$ | $8{,}961$ | $\pm1{,}346$ |
| *MPO, $Q$ raw or $z$-scored over the $N$ samples per state* |  |  |  |  |  |  |
| learned $\alpha$, raw | $7{,}990$ | $\pm88$ | $2{,}490$ | $\pm525$ | $7{,}853$ | $\pm245$ |
| learned $\alpha$, $z$-scored | $8{,}259$ | $\pm197$ | $3{,}863$ | $\pm988$ | $8{,}053$ | $\pm115$ |
| $\alpha=1$, raw | $\mathbf{10{,}309}$ | $\pm189$ | $\mathbf{4{,}868}$ | $\pm297$ | $\mathbf{9{,}601}$ | $\pm375$ |
| $\alpha=1$, $z$-scored | $9{,}624$ | $\pm240$ | $4{,}414$ | $\pm214$ | $9{,}389$ | $\pm78$ |

> **Figure 8.** V-MPO return at $20$M steps against a fixed temperature $\alpha$, with raw and $z$-scored advantages (mean $\pm$ standard deviation over seeds). Dashed lines mark the learned temperature with the same advantages.

### C.4 Advantage estimation

Table 10 varies V-MPO’s GAE $\lambda$ (Schulman et al. 2016). The default $\lambda=0.92$ scores highest on all three tasks at the full budget, level with Monte Carlo returns ($\lambda=1$) on HalfCheetah. One-step TD ($\lambda=0$) is the weakest setting on HalfCheetah and Walker2d, and Monte Carlo returns are the weakest on Humanoid, at under a third of the default’s return. On Humanoid the smaller values learn faster early, with $\lambda=0$ and $0.5$ well ahead of the default at $5$M steps, and then plateau lower (Figure 9), so a comparison at a fraction of the budget would rank them differently.

**Table 10.** V-MPO advantage estimation. Return at the full budget (mean $\pm$ standard deviation over seeds), with $^\dagger$ marking the default and bold the highest mean per block.

| Setting | HalfCheetah |  | Walker2d |  | Humanoid |  |
|:---|:---|:---|:---|:---|:---|:---|
| *V-MPO, GAE $\lambda$* |  |  |  |  |  |  |
| $\lambda=0$ (one-step TD) | $1{,}187$ | $\pm147$ | $563$ | $\pm394$ | $4{,}870$ | $\pm1{,}154$ |
| $\lambda=0.5$ | $1{,}881$ | $\pm115$ | $1{,}175$ | $\pm722$ | $7{,}517$ | $\pm1{,}160$ |
| $\lambda=0.92^\dagger$ | $\mathbf{2{,}401}$ | $\pm414$ | $\mathbf{2{,}548}$ | $\pm809$ | $\mathbf{8{,}282}$ | $\pm1{,}725$ |
| $\lambda=1$ (Monte Carlo to the rollout end) | $2{,}362$ | $\pm715$ | $1{,}474$ | $\pm426$ | $2{,}497$ | $\pm1{,}010$ |

### C.5 Top-k advantage filter

Removing the filter ($k=1$) is the weakest V-MPO setting on all three tasks, and the top-half default is the best, within one s.d. of the next setting on Walker2d and Humanoid (Table 11). For MPO, keeping the best quarter or half of the $N$ samples per state improves on the unfiltered default on all three tasks, by $26$ to $80\%$. The filter leaves throughput unchanged, because V-MPO’s *M-step* and trust region run over the full batch whatever $k$ is, and on identical cores the steps per second were the same for all $k$ within run-to-run variation.

**Table 11.** Top-$k$ advantage filter. Return at the full budget (mean $\pm$ standard deviation over seeds), with $^\dagger$ marking the default and bold the highest mean per block.

| Setting | HalfCheetah |  | Walker2d |  | Humanoid |  |
|:---|:---|:---|:---|:---|:---|:---|
| *V-MPO, kept fraction of the batch* |  |  |  |  |  |  |
| $k=0.25$ | $2{,}169$ | $\pm55$ | $2{,}360$ | $\pm757$ | $5{,}618$ | $\pm1{,}862$ |
| $k=0.5^\dagger$ | $\mathbf{2{,}401}$ | $\pm414$ | $\mathbf{2{,}548}$ | $\pm809$ | $\mathbf{8{,}282}$ | $\pm1{,}725$ |
| $k=0.75$ | $2{,}043$ | $\pm65$ | $1{,}652$ | $\pm763$ | $7{,}150$ | $\pm2{,}012$ |
| $k=1$ (no filter) | $1{,}564$ | $\pm128$ | $1{,}023$ | $\pm315$ | $1{,}712$ | $\pm926$ |
| *MPO, kept fraction of the $N$ samples per state* |  |  |  |  |  |  |
| $k=0.25$ | $\mathbf{10{,}530}$ | $\pm143$ | $\mathbf{4{,}488}$ | $\pm167$ | $\mathbf{10{,}123}$ | $\pm192$ |
| $k=0.5$ | $10{,}464$ | $\pm157$ | $4{,}224$ | $\pm274$ | $9{,}913$ | $\pm153$ |
| $k=1$ (no filter) | $7{,}990$ | $\pm88$ | $2{,}490$ | $\pm525$ | $7{,}853$ | $\pm245$ |

### C.6 Anchor sync period

For V-MPO, where the period counts batches of $8$ gradient updates, the longest period ($30$) is the weakest on all three tasks (within one s.d. on Humanoid), while the best period is $1$–$3$ on HalfCheetah and $3$–$10$ on Walker2d and Humanoid (Table 12). MPO’s period counts single gradient updates and sets the critic target. It collapses for periods of $5$ to $20$ on all three tasks, where $25$ of the $27$ runs end below a quarter of the default’s return, while periods of $1$ and $30$ and the default $200$ train normally. Splitting the two syncs at period $10$ on HalfCheetah isolates the cause. Syncing the critic target once per $10$ updates is harmless, the same period for the anchor collapses, and removing the policy optimizer’s momentum does not prevent the collapse. In the collapsed runs the policy’s standard deviation runs away to the upper bound ($e^2\approx7.4$, for actions in $[-1,1]$) while the covariance KL stays far above $\varepsilon_\Sigma$, so the covariance trust region stops holding when the anchor moves faster than the multiplier adapts. At period $1$ the KL to the anchor is zero when it is measured, the multipliers decay to zero, and the trust region is in effect switched off.

**Table 12.** Anchor sync period. Return at the full budget (mean $\pm$ standard deviation over seeds), with $^\dagger$ marking the default and bold the highest mean per block.

| Setting | HalfCheetah |  | Walker2d |  | Humanoid |  |
|:---|:---|:---|:---|:---|:---|:---|
| *V-MPO, anchor sync period (batches of 8 gradient updates)* |  |  |  |  |  |  |
| $1$ | $\mathbf{3{,}922}$ | $\pm2{,}231$ | $1{,}677$ | $\pm1{,}055$ | $6{,}853$ | $\pm1{,}873$ |
| $3$ | $3{,}474$ | $\pm1{,}739$ | $\mathbf{3{,}198}$ | $\pm1{,}573$ | $7{,}730$ | $\pm1{,}982$ |
| $5^\dagger$ | $2{,}401$ | $\pm414$ | $2{,}548$ | $\pm809$ | $8{,}282$ | $\pm1{,}725$ |
| $10$ | $2{,}080$ | $\pm76$ | $2{,}956$ | $\pm627$ | $\mathbf{9{,}202}$ | $\pm1{,}384$ |
| $30$ | $1{,}858$ | $\pm60$ | $883$ | $\pm219$ | $6{,}340$ | $\pm1{,}898$ |
| *MPO, anchor and critic-target sync period (gradient updates)* |  |  |  |  |  |  |
| $1$ | $\mathbf{8{,}709}$ | $\pm2{,}033$ | $3{,}174$ | $\pm1{,}285$ | $7{,}425$ | $\pm1{,}582$ |
| $5$ | $137$ | $\pm341$ | $92$ | $\pm144$ | $316$ | $\pm188$ |
| $10$ | $399$ | $\pm948$ | $1{,}391$ | $\pm1{,}603$ | $444$ | $\pm13$ |
| $20$ | $-169$ | $\pm364$ | $193$ | $\pm145$ | $2{,}704$ | $\pm3{,}389$ |
| $30$ | $7{,}999$ | $\pm1{,}290$ | $\mathbf{3{,}878}$ | $\pm376$ | $\mathbf{7{,}863}$ | $\pm1{,}740$ |
| $200^\dagger$ | $7{,}990$ | $\pm88$ | $2{,}490$ | $\pm525$ | $7{,}853$ | $\pm245$ |
| *MPO, which sync breaks at period 10* |  |  |  |  |  |  |
| anchor period $10$, critic-target period $200$ | $278$ | $\pm404$ | – |  | – |  |
| critic-target period $10$, anchor period $200$ | $\mathbf{8{,}092}$ | $\pm135$ | – |  | – |  |
| both periods $10$, no policy momentum | $-568$ | $\pm43$ | – |  | – |  |

### C.7 Reference: PPO and wall-clock cost

Table 13 sets the two defaults beside PPO, run at its own defaults with the 37 implementation details of Huang, Dossa, Raffin, et al. (2022). Like the EM methods, PPO is scored by the return of the deterministic policy, whereas published PPO results usually report the return of the stochastic training episodes. MPO is well ahead of PPO on HalfCheetah and Humanoid, and PPO leads on Walker2d. At $20$M steps V-MPO is far ahead of PPO on Humanoid and comparable on HalfCheetah and Walker2d.

**Table 13.** The EM defaults beside PPO. Return at the full budget (mean $\pm$ standard deviation over seeds), with the higher mean per budget in bold.

| Setting | HalfCheetah |  | Walker2d |  | Humanoid |  |
|:---|:---|:---|:---|:---|:---|:---|
| *$1$M steps ($3$M for MPO on Humanoid)* |  |  |  |  |  |  |
| PPO | $1{,}930$ | $\pm473$ | $\mathbf{3{,}434}$ | $\pm1{,}156$ | $593$ | $\pm24$ |
| MPO | $\mathbf{7{,}990}$ | $\pm88$ | $2{,}490$ | $\pm525$ | $\mathbf{7{,}853}$ | $\pm245$ |
| *$20$M steps* |  |  |  |  |  |  |
| PPO | $\mathbf{2{,}964}$ | $\pm1{,}307$ | $2{,}245$ | $\pm369$ | $566$ | $\pm69$ |
| V-MPO | $2{,}401$ | $\pm414$ | $\mathbf{2{,}548}$ | $\pm809$ | $\mathbf{8{,}282}$ | $\pm1{,}725$ |

Per environment step these results favour MPO, but its single-process build is the slowest. Table 14 times every default on one machine, with evaluation included, and converts the runs’ learning curves from steps to hours at the measured speed. MPO, with one gradient update per environment step, needs $2$h for $1$M steps and $6.3$h for Humanoid’s $3$M, whereas V-MPO completes $20$M steps in $35$ min to $1.6$h and PPO in $3.4$ to $4.9$h. After one hour V-MPO leads on Humanoid ($7{,}335$ against MPO’s $5{,}405$), MPO on HalfCheetah, and PPO on Walker2d, so sample efficiency and wall-clock efficiency rank the methods differently. These speeds describe our single-process implementations, whereas the original MPO and V-MPO collected data with many distributed actors.

**Table 14.** Wall-clock cost of the defaults, timed on one machine (Intel Xeon w5-2445 with one RTX 4090 and $2$ CPU threads, steady-state rate over a $4$-minute window, evaluation included). Top: time to the full budget. Bottom: return after one hour on the faster of CPU and GPU per method (GPU for MPO and V-MPO, CPU for PPO’s $20$M-step runs), from the runs’ evaluation curves with steps converted to hours. A run that finishes within the hour keeps the final return. Mean $\pm$ standard deviation over seeds, with the highest mean per task in bold.

| Setting | HalfCheetah |  | Walker2d |  | Humanoid |  |
|:---|:---|:---|:---|:---|:---|:---|
| *Time to the full budget* |  |  |  |  |  |  |
| MPO | 2.0 h |  | 2.0 h |  | 6.3 h |  |
| V-MPO, GPU | 35 min |  | 53 min |  | 1.6 h |  |
| V-MPO, 2 CPU threads | 45 min |  | 67 min |  | 2.0 h |  |
| PPO, $1$M steps, 2 CPU threads | 10 min |  | 11 min |  | 15 min |  |
| PPO, $20$M steps, 2 CPU threads | 3.4 h |  | 3.8 h |  | 4.9 h |  |
| *Return after one hour* |  |  |  |  |  |  |
| PPO | $2{,}579$ | $\pm1{,}012$ | $\mathbf{3{,}042}$ | $\pm338$ | $562$ | $\pm31$ |
| MPO | $\mathbf{7{,}028}$ | $\pm37$ | $2{,}231$ | $\pm1{,}454$ | $5{,}405$ | $\pm350$ |
| V-MPO | $2{,}401$ | $\pm414$ | $2{,}548$ | $\pm809$ | $\mathbf{7{,}335}$ | $\pm1{,}865$ |

### C.8 Learning curves

Figures 9 and 10 show the learning curves behind the main sweeps.

> **Figure 9.** V-MPO learning curves for evaluation return, mean $\pm$ standard deviation over seeds, smoothed over five evaluations.

> **Figure 10.** MPO learning curves for evaluation return, mean $\pm$ standard deviation over seeds, smoothed over five evaluations.

## D Monotonic Improvement and Convergence

This appendix states which guarantees apply to which families of the survey and credits every guarantee to the work it comes from. When the signal is fixed across iterations, the loop is generalized EM on one free energy and the evidence does not decrease (Appendix D.1). Appendix D.2 gives the proof. Appendix D.3 gives the lemmas that verify its assumption, and Appendix D.4 the rates under stronger conditions. Most surveyed methods instead re-estimate the signal from the current policy. For them, Appendix D.5 bounds the improvement of the expected return through the performance-difference lemma. Appendix D.6 lists which result applies to which family. Both results are known in substance. The first is classical generalized EM (Dempster et al. 1977; Wu 1983; Neal and Hinton 1998). The second is the improvement step of KL-regularized policy iteration, which is also policy mirror descent. Geist et al. (2019), Vieillard et al. (2020), Xiao (2022) and Lan (2023) analyze its convergence and rates. We state this step with explicit evaluation and projection errors, as Kakade and Langford (2002) do for conservative policy iteration.

### D.1 Monotonic-Improvement Guarantees

Let a context $x$ with response space $\mathcal{Y}$ be fixed, let $\Delta(\mathcal{Y})$ denote the probability simplex over responses, and let $\Pi_\Theta=\{\pi_\theta:\theta\in\Theta\}$ be the parametric policy class. We define $S_k$ as the per-iteration signal (a reward, an advantage, or a Bellman error), $\Omega_k \in \mathbb{R}^+$ as an *E-step* regularizer that encodes the reference anchors, the temperature, and filtering, and $\Psi_k \in \mathbb{R}^+$ as the *M-step* trust-region penalty. Then the update becomes

$$
q_{k+1}      \in \arg\max_{q\in\Delta(\mathcal{Y})}\big\{\langle q,S_k\rangle-\Omega_k(q)\big\}, \tag{42}
$$

$$
\theta_{k+1} \in \arg\max_{\theta\in\Theta}\big\{\mathbb{E}_{y\sim q_{k+1}}[\log\pi_\theta(y\mid x)]-\Psi_k(\pi_\theta,\pi_{\theta_k})\big\}. \tag{43}
$$

The *E-step* Equation (42) recovers the advantage-tilted target Equation (4) and, for a binary signal, the hard accept-if-correct filter (Lemma D.11). The *M-step* Equation (43) recovers the forward-KL weighted-maximum-likelihood projection Equation (5) together with the trust-region variants. When the signal does not change across iterations, $S_k=S$, both half-steps are coordinate ascents on one functional. Let the *E-step* regularizer be $\Omega_k(q)=\alpha\,D_{\mathrm{KL}}(q\,\|\,\pi_{\theta_k})+\sum_{j=1}^{N}w_j\,D_{\mathrm{KL}}(q\,\|\,\pi_j)$. It anchors on the current iterate with weight $\alpha>0$ and on $N\ge0$ fixed policies $\pi_j$, such as $\pi_{\mathrm{ref}}$, with weights $w_j>0$. Define the free energy

$$
\Phi(q,\theta)\;=\;\mathbb{E}_{y\sim q}\!\Big[\frac{S(y)}{\alpha}+\log\pi_\theta(y\mid x)\Big]\;+\;\mathcal{H}(q)\;-\;\sum_{j=1}^{N}\frac{w_j}{\alpha}\,D_{\mathrm{KL}}(q\,\|\,\pi_j). \tag{44}
$$

Since $\mathbb{E}_q[\log\pi_{\theta_k}]+\mathcal{H}(q)=-D_{\mathrm{KL}}(q\,\|\,\pi_{\theta_k})$, the *E-step* objective of Equation (42) equals $\alpha\,\Phi(q,\theta_k)$ exactly. The *E-step* therefore maximizes $\Phi(\cdot,\theta_k)$. The one term of $\Phi$ that depends on $\theta$ is $\mathbb{E}_q[\log\pi_\theta]$, which the *M-step* increases. The trust-region penalty $\Psi_k$ is not part of $\Phi$ (Lemma D.9). For the canonical loop with $N=0$, $\Phi$ is the evidence lower bound of Equation (1) with the optimality likelihood $p(\mathcal{O}{=}1\mid y,x)=\exp(S(y)/\alpha)$. This likelihood is improper unless $S\le0$. We call $\bar\Phi(\theta)=\max_{q\in\Delta(\mathcal{Y})}\Phi(q,\theta)$ the evidence. For $N=0$ it is the log-evidence

$$
\bar\Phi(\theta)\;=\;\max_{q\in\Delta(\mathcal{Y})}\Phi(q,\theta)\;=\;\log\mathbb{E}_{y\sim\pi_\theta}\!\big[\exp(S(y)/\alpha)\big]. \tag{45}
$$

With $N\ge1$ fixed anchors, Lemma D.8 gives $\bar\Phi(\theta)=\tfrac{W}{\alpha}\log\sum_{y\in\mathcal{Y}}\pi_\theta(y\mid x)^{\alpha/W}\prod_{j=1}^{N}\pi_j(y)^{w_j/W}e^{S(y)/W}$, where $W=\alpha+\sum_{j=1}^{N}w_j$. This reduces to Equation (45) when $N=0$. A binary acceptance likelihood $\mathbf{1}[y\in\mathcal{A}]$ is the case $\alpha=1$ and $S(y)=\log\mathbf{1}[y\in\mathcal{A}]$, which equals $-\infty$ outside $\mathcal{A}$. Then $\bar\Phi(\theta)=\log\pi_\theta(\mathcal{A})$. If $S_k$ is instead re-estimated from the current policy, every iteration ascends its own $\Phi_k$ and the inequalities below do not chain across iterations. Appendix D.5 treats that case. We take $\mathcal{Y}$ finite to keep the statements short. The arguments extend to densities under standard integrability conditions. The fixed-signal guarantee relies on the following standing condition, which Appendix D.6 checks for every family.

**Assumption D.1** (Generalized-EM admissibility). The signal $S_k=S$, the weight $\alpha$ and the fixed anchors $\pi_j$ with their weights $w_j$ do not change with $k$. Hence $\Phi$ of Equation (44) is the same functional at all iterations. In addition,

- for every $\theta_k$ the map $q\mapsto\Phi(q,\theta_k)$ attains a maximizer on $\Delta(\mathcal{Y})$, which the *E-step* returns,

- the *M-step* is ascent-valid, $\Phi(q_{k+1},\theta_{k+1})\ge\Phi(q_{k+1},\theta_k)$, and

- $\sup\limits_{k\ge0}\Phi(q_k,\theta_k)<\infty$.

**Theorem D.2** (Monotonic improvement and first-order stationarity). Let the iterates $\{(q_k,\theta_k)\}_{k\ge0}$ follow the update Equation (42)–Equation (43) and let Assumption D.1 hold. Then the paired update is monotonic, $\Phi(q_{k+1},\theta_{k+1})\ge\Phi(q_k,\theta_k)$ for all $k$. The evidence $\bar\Phi(\theta_k)=\max_q\Phi(q,\theta_k)$ does not decrease, and the bounded monotonic sequence $\{\Phi(q_k,\theta_k)\}$ converges to a finite limit $\Phi^\star$. Moreover, suppose the *M-step* satisfies $c$-sufficient ascent (Definition D.3) and denote $G_k\coloneqq-\nabla_\theta\Phi(q_{k+1},\theta)\big|_{\theta=\theta_k}$ as the *M-step* stationarity measure. Then the bound on the best iterate

$$
\min_{0\le k<k_{\max}}\|G_k\|^2\;\le\;\frac{\Phi^\star-\Phi(q_0,\theta_0)}{c\,k_{\max}}\;=\;O(1/k_{\max}) \tag{46}
$$

holds. Hence $G_k\to0$ and all accumulation points of $\{\theta_k\}$ are first-order stationary points of the evidence $\bar\Phi$.

Monotonic improvement and first-order stationarity are inherited from the classical generalized-EM analyses (Dempster et al. 1977; Wu 1983; Neal and Hinton 1998). The theorem applies when the likelihood does not change across iterations. One example is RWR or PoWER with a fixed return transform and temperature, where $y$ is a whole trajectory. Another is the zero-temperature loop with a fixed binary verifier or threshold (Lemma D.11), where the evidence is the log-probability of acceptance. A third is DAR with a frozen reward model and $\pi_{\mathrm{ref}}$ as a fixed anchor, although DAR as run falls outside the theorem (Appendix D.6). For the zero-temperature loop over several prompts, the same result holds for the summed evidence if the accepted samples of every prompt carry equal total weight. Pooled SFT weights every prompt by its number of accepted samples, so at $\theta_k$ the expected gradient is proportional to $\nabla_\theta\,\mathbb{E}_x\,\pi_\theta(\mathcal{A}_x)$, the gradient of the expected acceptance rate, where $\mathcal{A}_x$ is the accepted set of prompt $x$. The target is fixed in three further cases. These are RAML, a single RLHF step toward $\pi_{\mathrm{ref}}\exp(r/\alpha)$ with a frozen reward model, and a one-shot offline fit with a frozen critic. The *M-step* then ascends the fixed objective $\mathbb{E}_q[\log\pi_\theta]$, and the same conclusions hold for it. The evidence is not the expected return. For a Boltzmann likelihood, $\alpha\bar\Phi(\theta)=\alpha\log\mathbb{E}_{\pi_\theta}[\exp(S/\alpha)]$ is a risk-seeking certainty equivalent of $S$, which lies between $\mathbb{E}_{\pi_\theta}[S]$ and $\max_y S(y)$. Most surveyed methods instead re-estimate the signal from the current policy, as MPO, V-MPO, AWR and AWAC do with their critics. Every iteration then ascends a different free energy, so Theorem D.2 does not apply to them. Appendix D.5 treats them through the expected return. Within policy optimization, the closest earlier work is Rawlik et al. (2012). Their iteration $\pi_{k+1}\leftarrow\arg\min_\pi D_{\mathrm{KL}}(q_\pi\,\|\,p_{\pi_k})$ (their Equation (6)) tilts the previous iterate, as the *E-step* target Equation (4) does, but by soft values rather than by $Q^{\pi_k}$, because every later action of the trajectory is also latent (Section 3). Their Theorem 2 gives a weak sufficient condition for improvement. It states that any $\pi\neq\pi'$ with $D_{\mathrm{KL}}(q_\pi\|p_{\pi'})\le D_{\mathrm{KL}}(q_{\pi'}\|p_{\pi'})$ strictly lowers the expected cost. It is an analogue of our ascent-validity condition Assumption D.1(b), stated for the KL from the trajectory distribution of $\pi$ to the posterior instead of the forward KL of the *M-step*. Their Theorem 4 states that $\lim_{k}J(\pi_k)=\max_\pi J(\pi)$ for $J$, the negative of their expected cost, and their Equation (11) bounds the running average of $J(\pi_k)$ to within $O(1/k_{\max})$ of the return of any comparison policy, with a constant set by its divergence from $\pi_0$. This result has a stronger conclusion than ours and a narrower scope. It reaches the global optimum because the projection is exact and unconstrained over the simplex of stochastic policies, and $\pi_0$ has full support. Assumption D.1 asks for less, an *M-step* that ascends inside a parametric class $\Pi_\Theta$, and Theorem D.2 concludes less, first-order stationarity. The parametric case is not new either. Wang et al. (2018) bound the improvement of a parametric $\pi_\theta$ fitted to the tilted target. Their Proposition 1 allows a family of targets, namely any $\tilde\pi$ with $h_1(\tilde\pi)=h_1(\pi)+h_2(s,A^\pi)$ for increasing $h_1$ and $h_2(s,\cdot)$. This family contains the exponential tilt and its positive truncation. The zero-temperature gate of Section 5.2 is a limit of this family, not a member. The members $h_2(s,A^\pi)=\log(\mathbf{1}[A^\pi>0]+\epsilon)+C(s)$ are finite for $\epsilon>0$, and the gate is their $\epsilon\to0$ limit. Their Proposition 2 bounds a single step from the data-generating policy with its exact advantage. The improvement depends on two approximation divergences staying small. The projection error is $\min\{D_{\mathrm{KL}}(\pi_\theta\,\|\,\tilde\pi),D_{\mathrm{KL}}(\tilde\pi\,\|\,\pi_\theta)\}$ averaged over the states that the tilted policy $\tilde\pi$ visits. The bound therefore covers both forward-KL and reverse-KL fits. Proposition D.18 is a single-step result of the same kind. It uses the anchor’s own advantage and states the evaluation and projection errors explicitly. Theorem D.2 owes its monotonicity across iterations to the fixed signal. Remark D.12 and Appendix D.6 state what the results cover among the *M-steps* of Section 5.3 and the matching losses of Section 5.4. Appendix D.4 adds the rates that follow under two stronger conditions, a stochastic first-order oracle and an assumed population contraction.

### D.2 Quantitative ascent and the proof of monotonic improvement

We define two auxiliary notions to render the stationarity claim of Theorem D.2 quantitative.

**Definition D.3** (Sufficient ascent). Let $J:\Theta\to\mathbb{R}$ be differentiable and $\theta\mapsto\theta^{+}$ an update rule. The update is *ascent-valid* for $J$ if $J(\theta^{+})\ge J(\theta)$, and satisfies *$c$-sufficient ascent* ($c>0$) if $J(\theta^{+})\ge J(\theta)+c\,\|\nabla J(\theta)\|^{2}$.

**Proposition D.4** (Descent lemma). If $J$ is $L$-smooth and $\theta^{+}=\theta+\eta\,\nabla J(\theta)$ with $0<\eta\le 1/L$, then $J(\theta^{+})\ge J(\theta)+\tfrac{\eta}{2}\,\|\nabla J(\theta)\|^{2}$. In particular, $\eta=1/L$ yields $c=\tfrac{1}{2L}$.

*Proof.* Evaluating the $L$-smoothness quadratic lower bound $J(v)\ge J(u)+\langle\nabla J(u),v-u\rangle-\tfrac{L}{2}\|v-u\|^{2}$ at $u=\theta$, $v=\theta^{+}=\theta+\eta\nabla J(\theta)$ gives $J(\theta^{+})\ge J(\theta)+\eta(1-\tfrac{L\eta}{2})\|\nabla J(\theta)\|^{2}$, and $0<\eta\le1/L$ makes the bracket at least $\tfrac12$. ∎

*Proof of Theorem D.2.* The argument instantiates the generalized-EM monotonicity template of Dempster et al. (1977), Wu (1983), and Neal and Hinton (1998) on $\Phi$. *(Half-step ascent.)* By Assumption D.1(a), $q_{k+1}\in\arg\max_{q}\Phi(q,\theta_k)$, and since $q_k$ is feasible, $\Phi(q_{k+1},\theta_k)\ge\Phi(q_k,\theta_k)$. For the free energy this gap equals $(W/\alpha)\,D_{\mathrm{KL}}(q_k\,\|\,q_{k+1})\ge0$ by Lemma D.8. Assumption D.1(b) is exactly $\Phi(q_{k+1},\theta_{k+1})\ge\Phi(q_{k+1},\theta_k)$. *(Monotonic improvement.)* Chaining the two half-steps gives $\Phi(q_{k+1},\theta_{k+1})\ge\Phi(q_k,\theta_k)$, and $\{\Phi(q_k,\theta_k)\}$ is non-decreasing. Because the *E-step* is exact, $\Phi(q_{k+1},\theta_k)=\bar\Phi(\theta_k)$, so $\bar\Phi(\theta_{k+1})\ge\Phi(q_{k+1},\theta_{k+1})\ge\bar\Phi(\theta_k)$. Bounded above by Assumption D.1(c), it converges to a finite $\Phi^\star$, and the per-step gains $\Phi(q_{k+1},\theta_{k+1})-\Phi(q_k,\theta_k)\ge0$ telescope to $\Phi(q_{k_{\max}},\theta_{k_{\max}})-\Phi(q_0,\theta_0)\le\Phi^\star-\Phi(q_0,\theta_0)<\infty$. *(Stationarity.)* Since the *E-step* gain is nonnegative, the per-step gain dominates the *M-step* gain, which under $c$-sufficient ascent is at least $c\|G_k\|^2$. Hence $c\sum_{k<k_{\max}}\|G_k\|^2\le\Phi^\star-\Phi(q_0,\theta_0)$, and dividing by $c\,k_{\max}$ and bounding the minimum by the average gives Equation (46). Letting $k_{\max}\to\infty$, $\sum_k\|G_k\|^2<\infty$, so $G_k\to0$ and all accumulation points are first-order stationary by continuity. Here $G_k=-\nabla\bar\Phi(\theta_k)$ by the envelope theorem, because $q_{k+1}$ is the unique maximizer of $\Phi(\cdot,\theta_k)$ (Lemma D.6). ∎

**Remark D.5** (Scope of the fixed-signal result). The half-step and monotonicity arguments are the classical generalized-EM ascent of Dempster et al. (1977; Wu 1983; Neal and Hinton 1998). The best-iterate rate Equation (46) is the standard telescoping bound. These arguments do not apply when the signal is re-estimated from the current policy. Most surveyed methods are of this kind, and Appendix D.5 treats them.

### D.3 Shared lemmas for verifying admissibility

The following lemmas define the validity of the E and M steps in Assumption D.1. We give more details of the per-family admissibility in Appendix D.6.

**Lemma D.6** (E-step well-posedness and closed form). Let the *E-step* penalty be $\Omega_k(q)=\alpha\,D_{\mathrm{KL}}(q\,\|\,\pi_{\theta_k})+\sum_{j=1}^{N}w_j D_{\mathrm{KL}}(q\,\|\,\pi_j)$ as defined before Equation (44), with $\alpha>0$ and weights $w_j>0$. Let the signal $S_k$ be bounded and the anchors light-tailed. Then the map $q\mapsto\langle q,S_k\rangle-\Omega_k(q)$ is strictly concave on $\Delta(\mathcal{Y})$. The unique maximizer is the Boltzmann tilt of the geometric mixture of the anchors, $q^\star(y)\propto\pi_{\theta_k}(y)^{\alpha/W}\big(\prod_{j=1}^{N}\pi_j(y)^{w_j/W}\big)\exp(S_k(y)/W)$, where $W=\alpha+\sum_{j=1}^{N}w_j$ is the total anchor weight. In particular, Assumption D.1(a) holds.

The single-anchor case $N=0$, in which the current iterate is the sole anchor, is the closed form of Azar et al. (2012). Rawlik et al. (2012) and Wang et al. (2018) both cite it for this purpose. Lemma D.6 extends it to a geometric mixture of several anchors.

**Lemma D.7** (Log-opinion-pool collapse). By the logarithmic opinion-pool identity of Genest and Zidek (1986) and Heskes (1998), for $\bar\pi(y)\propto\prod_j\pi_j(y)^{w_j/W}$ one has $\sum_{j}w_j D_{\mathrm{KL}}(q\,\|\,\pi_j)=W\,D_{\mathrm{KL}}(q\,\|\,\bar\pi)+\mathrm{const}(q)$. Here the sums and the product run over all anchors, including the current iterate with weight $\alpha$, so $W$ is the same as in Lemma D.6. Any multi-anchor *E-step* therefore reduces to one effective anchor $\bar\pi$ at temperature scaled by $W$.

**Lemma D.8** (E-step ascent). With $q_{k+1}$ the tilt of Lemma D.6 and $\Phi$ as in Equation (44), $\Phi(q_{k+1},\pi_k)-\Phi(q,\pi_k)=$ $(W/\alpha)\,D_{\mathrm{KL}}(q\,\|\,q_{k+1})$ $\ge0$ for all $q\in\Delta(\mathcal{Y})$. The *E-step* gain is thus an exact KL (Bregman) gap and the *E-step* is ascent-valid. To see this, write $q_{k+1}=Z^{-1}\pi_{\theta_k}^{\alpha/W}\prod_j\pi_j^{w_j/W}e^{S/W}$. Then $\alpha\,\Phi(q,\theta_k)=W\log Z-W\,D_{\mathrm{KL}}(q\,\|\,q_{k+1})$.

**Lemma D.9** (Forward-KL / weighted-MLE *M-step* ascent). Let $J_k(\pi)=\mathbb{E}_{q_{k+1}}[\log\pi]-\Psi_k(\pi,\pi_k)$ with $\Psi_k\ge0$ and $\Psi_k(\pi_k,\pi_k)=0$. (i) The exact maximizer is the forward-KL projection $\arg\min_{\pi}D_{\mathrm{KL}}(q_{k+1}\,\|\,\pi)$ or its trust-region regularization. Any exact solve satisfies Assumption D.1(b), because $\mathbb{E}_{q_{k+1}}[\log\pi_{\theta_{k+1}}]\ge J_k(\pi_{\theta_{k+1}})\ge J_k(\pi_k)=\mathbb{E}_{q_{k+1}}[\log\pi_k]$ and no term of $\Phi$ other than $\mathbb{E}_{q_{k+1}}[\log\pi_\theta]$ depends on $\theta$. (ii) If the weights $q_{k+1}$ are bounded and $J_k$ is $L$-smooth, a detached-weight gradient step with stepsize $\le1/L$ satisfies $c$-sufficient ascent with $c=\tfrac{1}{2L}$ (Proposition D.4). This carries over to $\Phi(q_{k+1},\cdot)$ when $\nabla\Psi_k$ vanishes at $\pi_k$, as it does for a KL penalty.

**Lemma D.10** (Boundedness of $\Phi$). With nonnegative regularizers and a signal bounded above, (i) $\Phi(q,\theta)\le\mathbb{E}_q[S]/\alpha\le\sup_yS(y)/\alpha$ for all $q$ and $\theta$, because $\mathbb{E}_q[\log\pi_\theta]+\mathcal{H}(q)=-D_{\mathrm{KL}}(q\,\|\,\pi_\theta)\le0$ and the other KL terms are nonnegative. (ii) For a binary acceptance likelihood, $\Phi\le\log p_\theta(\mathcal{E})\le0$ for the acceptance event $\mathcal{E}$. In both cases $\sup_k\Phi(q_k,\pi_k)<\infty$, and Assumption D.1(c) holds.

**Lemma D.11** (Zero-temperature limits of the tilt). Let $q_\alpha(y)\propto\pi_{\mathrm{ref}}(y)\exp(S(y)/\alpha)$. (i) Let the signal be binary, $S(y)=\mathbf{1}[y\in\mathcal{A}]$ with $\pi_{\mathrm{ref}}(\mathcal{A})>0$. As $\alpha\to0$, the tilt $q_\alpha$ converges to the renormalized indicator $q_0(y)=\pi_{\mathrm{ref}}(y)\,\mathbf{1}[y\in\mathcal{A}]/\pi_{\mathrm{ref}}(\mathcal{A})$. With no limit taken, the same $q_0$ is the exact posterior under the binary likelihood $\mathbf{1}[y\in\mathcal{A}]$. It maximizes $\Phi(\cdot,\theta)$ for $\alpha=1$, $S=\log\mathbf{1}[y\in\mathcal{A}]$ and $\pi_{\mathrm{ref}}=\pi_\theta$. Hence Assumption D.1(a) holds, and accepted-sample fine-tuning is the forward-KL projection of Lemma D.9 onto $q_0$. A fixed threshold $\kappa$ on a graded reward $r$ is this case with $\mathcal{A}=\{y:r(y)\ge\kappa\}$. (ii) Let the signal be graded. Then $q_\alpha$ converges to $\pi_{\mathrm{ref}}$ renormalized on the maximizers of $S$ over the support of $\pi_{\mathrm{ref}}$. On $K$ samples from $\pi_{\mathrm{ref}}$, the self-normalized weights $e^{S(y_i)/\alpha}$ converge to uniform mass on the best samples, which is best-of-$K$ selection. (iii) Let the $K$ samples have distinct signal values and let $1<k<K$. No $\alpha>0$ gives uniform weights on the top $k$ samples, since all weights are positive. Nor does the limit $\alpha\to0$, which puts all weight on the best sample.

*Proof.* For (i), $q_\alpha(y)=\pi_{\mathrm{ref}}(y)\,e^{\mathbf{1}[y\in\mathcal{A}]/\alpha}\big/\big(\pi_{\mathrm{ref}}(\mathcal{A})\,e^{1/\alpha}+1-\pi_{\mathrm{ref}}(\mathcal{A})\big)$, which tends to $q_0(y)$. For (ii), let $S^\star$ be the maximum of $S$ on the support of $\pi_{\mathrm{ref}}$. Dividing the numerator and the denominator of $q_\alpha(y)$ by $e^{S^\star/\alpha}$ leaves terms that tend to $\pi_{\mathrm{ref}}(y)$ on the maximizers and to zero elsewhere. The same argument applies to the weights on $K$ samples. Part (iii) follows from (ii) and the positivity of the weights. ∎

**Remark D.12** (The non-weighted-MLE family). Taking the surrogate that an *M-step* ascends as the Lyapunov functional merely restates that the *M-step* ascends its own objective. It is silent on the return. Theorem D.2 needs a forward-KL fit, so it does not apply to this family. Proposition D.18 holds for any fitted policy. The target of SPU is the tilt $\pi_k\exp(\hat A_k/\alpha)$, so part (i) applies with anchor $\pi_k$, as for MPO. The target of Muesli reweights the prior $\pi_{\mathrm{prior}}$, an earlier iterate, by a clipped exponential of the advantage. If $\hat A$ estimates $A^{\pi_{\mathrm{prior}}}$, part (ii) applies with anchor $\pi_{\mathrm{prior}}$ and bounds $J(\pi_{k+1})-J(\pi_{\mathrm{prior}})$. AWR reweights the behavior policy $\mu$ by a clipped exponential of $\hat A$. If $\hat A$ estimates $A^{\mu}$, part (ii) applies with anchor $\mu$ and bounds $J(\pi_{k+1})-J(\mu)$. In every case, the bound loses force once the fitted policy strays far from the target. The other seven methods have no such target. The targets of SAC and VIREL are not anchored on the current policy. SAC does not inherit the soft policy improvement result of Haarnoja, Zhou, Abbeel, et al. (2018), which concerns the entropy-regularized return, since the gradient steps on the state-averaged KL need not lower the KL at every state (Section 5.3). EXO and $f$-PO fit a fixed target restricted to the sampled responses. The negative-likelihood branch of PMPO pushes probability away from rejected responses and fits no target. MaxMin-RLHF and AWM use the clipped-ratio steps of PPO and GRPO respectively, which fit no target. For these seven methods, this appendix gives no guarantee on the return.

### D.4 Tiered conditions and convergence rates

In this subsection we define the assumptions required for the convergence rates, and we specify the per-family rates in Appendix D.6.

**Assumption D.13** (Step stability and finite second moments). *(Optional. Part (a) appears in the discussion of Proposition D.18.)* (a) *Bounded per-step shift:* $D_{\mathrm{KL}}(\pi_{\theta_{k+1}}\,\|\,\pi_{\theta_k})\le B<\infty$, enforced by a trust region, clipped exponent, bounded mixture weights, or top-$k$ truncation with bounded truncation error. (b) *Finite second moments* of the importance ratios $w_k=q_{k+1}/\pi_{\theta_k}$ and of the stochastic *M-step* directions.

**Assumption D.14** (Stochastic first-order oracle). In addition to the fixed signal, anchors and weights of Assumption D.1 and parts (a) and (c), but not part (b), since a stochastic *M-step* need not ascend $\Phi$ at every iteration, the surrogate $\Phi_k(\theta)\coloneqq\Phi(q_{k+1},\theta)$ satisfies **(S1)** $\theta\mapsto\Phi_k(\theta)$ is $L$-smooth uniformly in $k$, **(S2)** the *M-step* uses a stochastic ascent direction $g_k$ with $\mathbb{E}[g_k\mid\theta_k]=\nabla\Phi_k(\theta_k)$ and variance $\le\sigma^2$, and **(S3)** $\theta_{k+1}=\theta_k+\eta\,g_k$ with $\eta\le1/L$.

**Theorem D.15** (Unified non-asymptotic stationarity). Under Assumption D.14 with $\eta=1/L$,
$$
\tfrac{1}{k_{\max}}\textstyle\sum_{k=0}^{k_{\max}-1}\mathbb{E}\big\|\nabla\Phi_k(\theta_k)\big\|^2\;\le\;\tfrac{2L\,(\sup\Phi-\Phi(q_0,\theta_0))}{k_{\max}}\;+\;\sigma^2 .
$$
Thus $\sigma=0$ gives the deterministic rate $O(1/k_{\max})$. With noise, the constant step $\eta=\min\{1/L,\eta_0/\sqrt{k_{\max}}\}$ gives $O(1/\sqrt{k_{\max}})$. A decreasing schedule with $\sum_k\eta_k=\infty$ and $\sum_k\eta_k^2<\infty$ gives $\liminf_k\mathbb{E}\|\nabla\Phi_k(\theta_k)\|^2=0$. Lemma D.10 gives $\sup\Phi<\infty$.

*Proof sketch.* Apply the descent lemma (Proposition D.4) to the ascent step (S3), take conditional expectations using (S2) and telescope. Since the exact *E-step* does not decrease $\Phi$, this gives $\tfrac{\eta}{2}\sum_{k<k_{\max}}\mathbb{E}\|\nabla\Phi_k(\theta_k)\|^2\le\sup\Phi-\Phi(q_0,\theta_0)+k_{\max}L\eta^2\sigma^2/2$ for any $\eta\le1/L$. Ghadimi and Lan (2013) derive the constant-step rate for stochastic gradient methods on smooth nonconvex objectives. The decreasing-step claim uses the step-size conditions of Robbins and Monro (1951), $\sum_k\eta_k=\infty$ and $\sum_k\eta_k^2<\infty$. With these steps, the telescoped bound gives $\sum_k\eta_k\,\mathbb{E}\|\nabla\Phi_k(\theta_k)\|^2<\infty$, so $\liminf_k\mathbb{E}\|\nabla\Phi_k(\theta_k)\|^2=0$, as in the analysis of stochastic gradient methods with zero-mean, bounded-variance noise by Bertsekas and Tsitsiklis (2000). ∎

**Assumption D.16** (Population contraction and empirical concentration). Let $M$ be the population EM-PO operator of an exact-projection method, with fixed point $\pi^\star$ and a policy metric $\operatorname{dist}$. On a neighborhood $\mathbb{B}=\{\pi:\operatorname{dist}(\pi,\pi^\star)\le\zeta_{\mathbb{B}}\}$, (a) *contraction* $\operatorname{dist}(M(\pi),\pi^\star)\le\gamma_M\,\operatorname{dist}(\pi,\pi^\star)$ with $\gamma_M\in(0,1)$, and (b) *concentration* $\sup_{\pi\in\mathbb{B}}\operatorname{dist}(M_N(\pi),M(\pi))\le\zeta_N$ at all iterations simultaneously, with probability at least $1-\delta$.

**Theorem D.17** (Linear convergence under an assumed contraction). Under Assumption D.16 with $\pi_0\in\mathbb{B}$ and $\zeta_N\le(1-\gamma_M)\zeta_{\mathbb{B}}$, the sampled iterates $\pi_{k+1}=M_N(\pi_k)$ satisfy, with probability at least $1-\delta$,
$$
\operatorname{dist}(\pi_k,\pi^\star)\;\le\;\gamma_M^{k}\,\operatorname{dist}(\pi_0,\pi^\star)\;+\;\frac{\zeta_N}{1-\gamma_M},\qquad k=0,1,2,\dots,
$$
so the iterates converge linearly to a ball of radius $\zeta_N/(1-\gamma_M)$ around $\pi^\star$.

*Proof sketch.* The triangle inequality with Assumption D.16 gives the affine recursion $\operatorname{dist}(\pi_{k+1},\pi^\star)\le\zeta_N+\gamma_M\,\operatorname{dist}(\pi_k,\pi^\star)$, which keeps the iterates in $\mathbb{B}$ when $\zeta_N\le(1-\gamma_M)\zeta_{\mathbb{B}}$ and unrolls to the stated bound. The high-probability qualifier is inherited from Assumption D.16(b) (Balakrishnan et al. 2017). ∎

The theorem does no more than unroll the contraction it assumes. We do not show that Assumption D.16 holds for MPO or for any other surveyed method, so the theorem gives no rate for them. A tighter trust region shortens the steps to the fixed point and so moves $\gamma_M$ closer to one. As the step grows to the exact greedy update, the update becomes policy iteration, and the values contract at rate $\gamma$. Xiao (2022) and Lan (2023) prove linear rates for policy mirror descent with geometrically increasing step sizes. For MPO, $\zeta_N$ would collect the errors from sampling finitely many actions per state and from the Retrace critic (Munos et al. 2016).

### D.5 Improvement of the return when the signal is re-estimated

When the signal is an advantage re-estimated at the anchor, as in MPO and V-MPO, every iteration ascends its own free energy and Theorem D.2 does not apply. We instead bound the change in the expected return $J$ through the performance-difference lemma of Kakade and Langford (2002). In a discounted MDP with $\gamma\in[0,1)$ and bounded rewards, any two policies $\pi$ and $\pi'$ satisfy $J(\pi')-J(\pi)=\frac{1}{1-\gamma}\mathbb{E}_{s\sim d^{\pi'}}\mathbb{E}_{a\sim\pi'(\cdot\mid s)}[A^{\pi}(s,a)]$. Here $d^{\pi'}$ is the discounted state-visitation distribution of Section 2.

**Proposition D.18** (Improvement of the return). Consider a discounted MDP with $\gamma\in[0,1)$ and bounded rewards. Let $\pi_k$ be an anchor policy with advantage $A^{\pi_k}$ and estimate $\hat A_k$, let $q_{k+1}(\cdot\mid s)$ be a target at every state, and let $\pi_{k+1}$ be any fitted policy. At the state $s$ of the outer expectation, write $\hat A=\hat A_k(s,\cdot)$, $A=A^{\pi_k}(s,\cdot)$ and $\mathbb{E}_\pi[\hat A]=\mathbb{E}_{a\sim\pi(\cdot\mid s)}[\hat A_k(s,a)]$. Then

$$
J(\pi_{k+1})-J(\pi_k)\;\ge\;\frac{1}{1-\gamma}\,\mathbb{E}_{s\sim d^{\pi_{k+1}}}\Big[\mathbb{E}_{\pi_{k+1}}[\hat A]-\mathbb{E}_{\pi_k}[\hat A]-2\,\|\hat A-A\|_\infty\Big]. \tag{47}
$$

Let $\Gamma_k(s)=\mathbb{E}_{q_{k+1}}[\hat A]-\mathbb{E}_{\pi_k}[\hat A]$ be the gain of the *E-step* in the estimated advantage. The fitted policy then satisfies

$$
\mathbb{E}_{\pi_{k+1}}[\hat A]-\mathbb{E}_{\pi_k}[\hat A]\;\ge\;\Gamma_k(s)-2\,\|\hat A\|_\infty\,D_{\mathrm{TV}}\big(q_{k+1}(\cdot\mid s),\pi_{k+1}(\cdot\mid s)\big). \tag{48}
$$

(i) For the tilt $q_{k+1}(\cdot\mid s)\propto\pi_k(\cdot\mid s)\exp(\hat A/\alpha)$ at any $\alpha>0$, including an $\alpha$ set by a dual, $\Gamma_k(s)=\alpha\big[D_{\mathrm{KL}}(q_{k+1}\,\|\,\pi_k)+D_{\mathrm{KL}}(\pi_k\,\|\,q_{k+1})\big]$. This is $\alpha$ times the Jeffreys divergence between the target and the anchor at $s$. (ii) More generally, $\Gamma_k(s)\ge0$ whenever $q_{k+1}(a\mid s)\propto\pi_k(a\mid s)\,\phi_s(\hat A_k(s,a))$ for a function $\phi_s$ that is nonnegative and nondecreasing with $\mathbb{E}_{\pi_k}[\phi_s(\hat A)]>0$. This case covers clipped and truncated tilts, top-$k$ filters, best-of-$K$ and top-$k$ selection among $K$ samples, and accept-if-correct gates.

*Proof.* By the performance-difference lemma, $J(\pi_{k+1})-J(\pi_k)=\frac{1}{1-\gamma}\mathbb{E}_{s\sim d^{\pi_{k+1}}}\mathbb{E}_{\pi_{k+1}}[A]$. At a fixed state, $\mathbb{E}_{\pi_k}[A]=0$ gives
$$
\mathbb{E}_{\pi_{k+1}}[A]\;=\;\mathbb{E}_{\pi_{k+1}}[\hat A]-\mathbb{E}_{\pi_k}[\hat A]+\mathbb{E}_{\pi_k}[\hat A-A]+\mathbb{E}_{\pi_{k+1}}[A-\hat A],
$$
and the last two terms are both at least $-\|\hat A-A\|_\infty$. This proves Equation (47). For Equation (48), $\mathbb{E}_{\pi_{k+1}}[\hat A]\ge\mathbb{E}_{q_{k+1}}[\hat A]-2\|\hat A\|_\infty D_{\mathrm{TV}}(q_{k+1},\pi_{k+1})$, because $|\mathbb{E}_p[f]-\mathbb{E}_{p'}[f]|\le2\|f\|_\infty D_{\mathrm{TV}}(p,p')$. For (i), the tilt gives $\hat A=\alpha\log(q_{k+1}/\pi_k)+\alpha\log Z$. Taking expectations under $q_{k+1}$ and under $\pi_k$ and subtracting removes $\log Z$ and leaves the two KL terms. For (ii), $\Gamma_k=\mathbb{E}_{\pi_k}[\hat A\,\phi_s(\hat A)]/\mathbb{E}_{\pi_k}[\phi_s(\hat A)]-\mathbb{E}_{\pi_k}[\hat A]\ge0$, because two nondecreasing functions of the same random variable are positively correlated by Chebyshev’s association inequality. Best-of-$K$ and top-$k$ selection fall under (ii), because the probability of selecting a sample is a nondecreasing function of its value of $\hat A$. ∎

The gains $\mathbb{E}_{\pi_{k+1}}[\hat A]-\mathbb{E}_{\pi_k}[\hat A]$ and $\Gamma_k(s)$ do not change when a state-dependent constant $c(s)$ is added to $\hat A$, and the proof holds with $\hat A-c(s)$ in place of $\hat A$ in the two error terms. The critic error $\|\hat A-A\|_\infty$ may therefore be replaced by $\inf_{c}\|\hat A-A-c(s)\|_\infty$, which is at most $\|\hat Q-Q^{\pi_k}\|_\infty$ when the target tilts by a $Q$-critic $\hat Q$, as in MPO. Likewise, $\|\hat A\|_\infty$ in Equation (48) may be replaced by $\tfrac12\big(\max_a\hat A_k(s,a)-\min_a\hat A_k(s,a)\big)$.

The total-variation term in Equation (48) comes from $|\mathbb{E}_p[f]-\mathbb{E}_{p'}[f]|\le2\|f\|_\infty D_{\mathrm{TV}}(p,p')$. For continuous actions, suppose that $a\mapsto\hat A_k(s,a)$ is $L_s$-Lipschitz. The Kantorovich–Rubinstein duality then gives $|\mathbb{E}_p[\hat A]-\mathbb{E}_{p'}[\hat A]|\le L_s\,W_1(p,p')\le L_s\,W_2(p,p')$, where $W_1$ and $W_2$ are the Wasserstein distances of order one and two, so Equation (48) also holds with $L_s\,W_2\big(q_{k+1}(\cdot\mid s),\pi_{k+1}(\cdot\mid s)\big)$ in place of $2\|\hat A\|_\infty D_{\mathrm{TV}}\big(q_{k+1}(\cdot\mid s),\pi_{k+1}(\cdot\mid s)\big)$. This is the form in which a Wasserstein bound on the fit, such as that of Benton, Deligiannidis, et al. (2024) for flow matching, enters the proposition. It requires a Lipschitz critic, whose constant can be large for a learned $\hat A$, and a small Wasserstein distance does not by itself imply a small total-variation distance.

With exact evaluation, $\hat A_k=A^{\pi_k}$, and exact projection, $\pi_{k+1}=q_{k+1}$, the tilt gives $J(\pi_{k+1})-J(\pi_k)\ge\frac{\alpha}{1-\gamma}\mathbb{E}_{s\sim d^{\pi_{k+1}}}\big[D_{\mathrm{KL}}(q_{k+1}\,\|\,\pi_k)+D_{\mathrm{KL}}(\pi_k\,\|\,q_{k+1})\big]\ge0$. This is the improvement step of policy mirror descent with step size $1/\alpha$. Geist et al. (2019), Vieillard et al. (2020), Xiao (2022) and Lan (2023) analyze its convergence to an optimal policy and the rates under exact and inexact evaluation. We do not re-derive these results. The bound has the same form as the LPO bound of Qu et al. (2026) on $\Delta^{K-1}$. Both bounds trade a Jeffreys-divergence gain against a penalty linear in the total-variation error of the projection. The bound of Wang et al. (2018) for MARWIL is the corresponding single-step result for a behavior anchor.

Three limits apply when the bound is used for a method. First, Equation (48) is vacuous unless the fitted policy is close to the target. When a trust region stops the *M-step* short of the target, Equation (47) is the relevant form. Improvement then needs the fitted policy to raise the estimated advantage. Second, the bound is taken under $d^{\pi_{k+1}}$. The *M-step* instead reduces the projection error under its own training distribution, which is $d^{\pi_k}$ on-policy, a replay buffer or an offline dataset. Pinsker’s inequality, $D_{\mathrm{TV}}\le\sqrt{D_{\mathrm{KL}}(q_{k+1}\,\|\,\pi_{k+1})/2}$, links that error to the forward KL that the weighted-MLE *M-step* minimizes. A bounded per-step shift (Assumption D.13(a)) keeps $d^{\pi_{k+1}}$ close to $d^{\pi_k}$, as in the analyses of conservative policy iteration and TRPO (Kakade and Langford 2002; Schulman et al. 2015). With $\gamma=0$, as in single-turn language-model training, $d^{\pi_{k+1}}$ is the fixed prompt distribution and this issue does not arise. Third, the error term uses the advantage of the anchor. The bound therefore needs the estimated advantage to be that of the anchor. Appendix D.6 lists the methods for which this holds.

### D.6 Which result applies to which family

The methods named under a family (both in the paragraphs below and in Table 15) are a representative sample of Appendix B, not an exhaustive list. The analysis is at the level of the shared *E-step* tilt and *M-step* projection, and extends to the remaining members of the family that share this structure. For every family we state which result applies. Theorem D.2 applies when the signal is fixed across iterations. Proposition D.18 applies when the target reweights an anchor by a nondecreasing function of that anchor’s own advantage. Neither applies otherwise. Theorem D.15 adds a rate where Theorem D.2 applies and the *M-step* is a stochastic gradient step. We do not show the contraction of Assumption D.16 for any surveyed method.

**Table 15.** Which result of this appendix applies to which family. Theorem D.2 needs a signal fixed across iterations and concerns the evidence $\bar\Phi$. Proposition D.18 needs a target that reweights an anchor by a nondecreasing function of that anchor’s own advantage. It concerns the expected return and needs both the critic error and the distance from the fitted policy to the target to be small.

| Family | Fixed signal (Theorem D.2) | Re-estimated signal (Proposition D.18) |
|:---|:---|:---|
| Canonical EM | RWR and PoWER with a fixed return transform and temperature | MPO and V-MPO against the iterate. AWR and MARWIL against their behavior policy, as IQL at $\chi=1/2$. Not AWAC, ICQ or IQL with $\chi>1/2$ directly |
| Exact-projection | RAML (fixed target), DAR with a frozen reward model apart from batch standardization, weight clipping and few gradient steps | MCTS-RPO, whose critic error is the gap between the search values and $Q^{\pi_k}$ and need not vanish. LPO through its own bound on $\Delta^{K-1}$. TPO through part (i) on $\Delta^{K-1}$, at $\alpha$ times the within-group standard deviation. Not CRR directly |
| Zero-temperature | A fixed binary verifier or threshold with per-prompt weighting, as in ReST$^{\mathrm{EM}}$, or pooled, as in STaR with sampled traces and no rationalization, for the log of the expected acceptance rate, if every *M-step* restarted from the base model is ascent-valid | The same gates and best-of-$K$ or top-$k$ selection (RAFT) with $\gamma=0$ |
| Non-weighted-MLE | None | SPU with anchor $\pi_k$. Muesli with anchor $\pi_{\mathrm{prior}}$. None for SAC (for the entropy-regularized return, see Section 5.3), VIREL, EXO, $f$-PO, PMPO, MaxMin-RLHF or AWM |
| Matching-loss | None | Through the target where the weight increases with the advantage (DAWR, QVPO). Projection error bounded by the excess matching loss, up to the noise-level weighting, in total variation for diffusion policies. For flow matching, through a Wasserstein bound and a Lipschitz critic |

**Canonical EM family (RWR, PoWER, MPO, V-MPO, AWAC, AWR, QWR, REPS, IQL, ICQ, MARWIL).** With a fixed return transform and temperature, RWR and PoWER are the fixed-signal case. Lemmas D.6 to D.10 give Assumption D.1. Theorem D.2 then shows that the evidence, which is the logarithm of the expected transformed return, does not decrease. The other methods of the family re-estimate the advantage at every iteration. MPO and V-MPO reweight the current iterate by a nondecreasing function of its own advantage, and V-MPO keeps the top half of the batch. AWR and MARWIL reweight their behavior policy by its advantage. Proposition D.18 therefore applies to these four methods, with $\pi_k$ as the anchor for MPO and V-MPO and $\mu$ for AWR and MARWIL. V-MPO sets one filter threshold for the whole batch instead of one per state. At a state $s$ where the filter keeps no action, we set $q_{k+1}(\cdot\mid s)=\pi_k(\cdot\mid s)$, so that $\Gamma_k(s)=0$. Such a state has zero weight in V-MPO’s weighted log-likelihood and enters the *M-step* through the KL trust region $D_{\mathrm{KL}}(\pi_k(\cdot\mid s)\,\|\,\pi_\theta(\cdot\mid s))\le\varepsilon_M$. AWAC, IQL and ICQ reweight a behavior anchor by the advantage of the current policy or by an expectile value. The proposition does not apply to them directly. The exception is IQL with the expectile $\chi=1/2$, at which the value functions estimate those of the behavior policy, so the proposition applies with anchor $\mu$, as for AWR (Section 4).

**Exact-projection family (MCTS-RPO, CRR, RAML, DAR, LPO, TPO).** RAML has a fixed target, so the *M-step* ascends a single objective. This is the fixed-target case of Theorem D.2. With a frozen reward model and $\pi_{\mathrm{ref}}$ as a fixed anchor, the idealized DAR loop is covered by Theorem D.2. DAR as run is not, because batch standardization rescales the signal at every iteration, weight clipping replaces the exact *E-step* target (Assumption D.1(a)), and the *M-step* takes a few stochastic gradient steps that need not be ascent-valid (Assumption D.1(b)). MCTS-RPO reweights $\pi_k$ by $\alpha_N/(\nu-Q)$, which increases with $Q$. Proposition D.18 therefore applies, with the search-value error as the critic error. This error is measured against $Q^{\pi_k}$, but the search values estimate the value of the tree policy. The error therefore need not vanish as the simulation budget grows, and the bound can be vacuous. CRR reweights the behavior policy by the advantage of the current policy, so it is not covered directly, with either weight. The binary weight is a nondecreasing function of that advantage, but the proposition needs the advantage of the anchor $\mu$, as for AWAC. Qu et al. (2026) prove a bound for LPO on the sampled simplex $\Delta^{K-1}$ that holds for either projection. It has the form of Proposition D.18, a Jeffreys-divergence gain against a penalty linear in the total-variation error of the projection. TPO tilts $\pi_k$, renormalized over the $K$ candidates of a prompt $x$, by $\exp(u_i/\alpha)$, where $u_i=(R_i-m_x)/\mathrm{sd}_x$ standardizes the rewards within the group. The advantage of the renormalized anchor on the candidates differs from $\mathrm{sd}_x\,u_i$ by a constant, so on the candidates this target is the tilt of Proposition D.18(i) at the temperature $\alpha\,\mathrm{sd}_x$. With $\gamma=0$ and the rewards of the candidates observed, this advantage is exact and the error term vanishes. The listwise reward on the candidates then gains $\alpha\,\mathrm{sd}_x$ times the Jeffreys divergence between target and anchor, against the same penalty in the total-variation error of the projection, whenever $\mathrm{sd}_x>0$. As for LPO, the result concerns the sampled candidates, not the full response space.

**Zero-temperature (STaR, ReST$^{\mathrm{EM}}$, M-STaR, TRICE, RAFT).** With a fixed binary verifier, the gate is the exact posterior under the likelihood $\mathbf{1}[\mathrm{correct}]$ (Lemma D.11(i)). Rejection sampling draws from this posterior exactly, and accepted-set SFT is the forward-KL projection of Lemma D.9. Theorem D.2 then shows that the log-probability of a correct answer does not decrease under an exact *M-step*, that is, one that maximizes or ascends the population objective $\mathbb{E}_{\hat q}[\log\pi_\theta]$. A fit to a finite accepted set maximizes an unbiased Monte Carlo estimate of this objective, and the sampling error, which this appendix does not bound, can break the ascent (Section 5.2). Across prompts, this needs the accepted samples of every prompt to carry equal total weight. Pooled SFT weights every prompt by its number of accepted samples, so at $\theta_k$ the expected gradient is proportional to $\nabla_\theta\,\mathbb{E}_x\,\pi_\theta(\mathcal{A}_x)$, the gradient of the expected acceptance rate, where $\mathcal{A}_x$ is the accepted set of prompt $x$. The result covers ReST$^{\mathrm{EM}}$ with per-prompt weighting, which its per-problem cap approximates. STaR samples one trace per problem and pools the accepted ones. Treating the prompt as part of the response, the same theorem then applies with evidence $\log\mathbb{E}_x\pi_\theta(\mathcal{A}_x)$, the log of the expected acceptance rate. This covers STaR except for greedy decoding and the rationalization step, since they do not draw from $\hat q$. Both methods restart every *M-step* from the base model. The maximizer of $\mathbb{E}_{\hat q}[\log\pi_\theta]$ over $\Theta$ does not depend on the starting point, so the restart is harmless for an exact *M-step*. A fit with a limited training budget is ascent-valid (Assumption D.1(b)) exactly when it reaches the value of this objective at $\theta_k$, which the budget does not ensure. A fixed threshold on a graded reward is the same case. As targets over the full response space, best-of-$K$ (RAFT) and top-$k$ selection with $k>1$ are not limits of the tilt (Lemma D.11(ii) and (iii)). Like the gate, both reweight $\pi_k$ by a nondecreasing function of the reward. Proposition D.18 therefore applies to all of them with $\gamma=0$.

**Non-weighted-MLE family (SPU, SAC, VIREL, EXO, $f$-PO, MaxMin-RLHF, Muesli, PMPO, AWM).** Remark D.12 states what applies. Proposition D.18(i) applies to SPU with anchor $\pi_k$, and Proposition D.18(ii) applies to Muesli with anchor $\pi_{\mathrm{prior}}$. The bound of Qu et al. (2026) on $\Delta^{K-1}$ covers the reverse-KL form of LPO. For SAC, VIREL, EXO, $f$-PO, PMPO, MaxMin-RLHF and AWM, this appendix gives no guarantee on the return. SAC does not inherit the soft policy improvement result of Haarnoja, Zhou, Abbeel, et al. (2018) for the entropy-regularized return (Section 5.3). MaxMin-RLHF and AWM are boundary cases (Table 4).

**Matching-loss family (generative policies: QVPO, DRWR, DAWR, GMPO).** The matching loss replaces the forward-KL fit, so Theorem D.2 does not apply. Proposition D.18 applies through the target wherever the weight is a nondecreasing function of the anchor’s advantage. This holds for the exponentiated advantage of DAWR. It also holds for the weight of QVPO, which is linear in a floored $Q$ or in $\max(Q-\bar V,0)$. The matching loss controls that distance through its excess, up to a factor set by the noise-level weighting (Section 5.4). This holds in total variation for score-based diffusion policies. For flow matching the available bound is on the Wasserstein distance, which enters Proposition D.18 through the Lipschitz form of the error term (Appendix D.5). With enough capacity, the fitted policy equals the target at the population optimum of the EFM loss. A learned $Q$ or an approximate regression leaves a gap (Section 5.4). We leave a complete analysis of this family open.

[^1]: Code: <https://github.com/agent-lab/em-policy-optimization-survey>.
