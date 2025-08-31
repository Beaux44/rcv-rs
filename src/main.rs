use rayon::prelude::*;
use std::{io::{self, Write}};
use ahash::AHashMap as HashMap;
use rand_distr::{Distribution, Binomial};
use smallvec::SmallVec;
const MAX_BALLOT_SIZE: usize = 24;

#[derive(Debug)]
struct Winner {
    name: String,
    votes: usize,
}

#[derive(Clone, PartialEq, Eq, Debug, Hash)]
struct Ballot {
    seq: SmallVec<[u8; MAX_BALLOT_SIZE]>
}

enum BallotStorage {
    Dense(Vec<u8>, Vec<u8>),
    Sparse(HashMap<Ballot, usize>, Vec<u8>),
}

impl BallotStorage {
    fn new(perm_count: usize, num_voters: usize, ballot_size: usize) -> Self {
        if perm_count < 10_000_000 && perm_count < num_voters / 2 {
            BallotStorage::Sparse(HashMap::new(), vec![0u8; perm_count])
        } else {
            BallotStorage::Dense(vec![0u8; num_voters * ballot_size], vec![0u8; num_voters])
        }
    }
}

struct Election {
    candidates: Vec<String>,
    ballot_size: usize,
    num_voters: usize,
    ballot_count: usize,
    storage: BallotStorage,
    active: Vec<bool>,
}

fn dirichlet_sample(rng: &mut impl rand::Rng, alpha: f64, m: usize) -> Vec<f64> {
    let gamma = rand_distr::Gamma::new(alpha, 1.0).unwrap();
    let samples: Vec<f64> = (0..m).map(|_| gamma.sample(rng)).collect();
    let sum: f64 = samples.iter().sum();
    samples.into_iter().map(|x| x.abs() / sum).collect()
}

fn multinomial_sample(n: usize, m: usize) -> Vec<usize> {
    let mut rng = rand::rng();
    let mut counts = vec![0; m];
    let probs = dirichlet_sample(&mut rng, 0.5, m);
    let mut remaining = n;

    for i in 0..m - 1 {
        let p = probs[i] / probs[i..].iter().sum::<f64>();
        let bin = Binomial::new(remaining as u64, p).unwrap();
        let sample = bin.sample(&mut rng) as usize;
        counts[i] = sample;
        remaining -= sample;
    }
    counts[m - 1] = remaining;
    counts
}

fn partial_permutations_strategy(storage: &mut BallotStorage, nc: usize, ballot_size: usize, num_voters: usize) {
    match storage {
        BallotStorage::Dense(ballots, _) => {
            let perms = generate_partial_permutations(nc, ballot_size);
            ballots.par_chunks_mut(ballot_size).for_each(|row| {
                let p = &perms[fastrand::usize(0..perms.len())];
                row.copy_from_slice(p);
            });
        },
        BallotStorage::Sparse(ref mut map, _) => {
            let perms = generate_partial_permutations(nc, ballot_size);
            let counts = multinomial_sample(num_voters, perms.len());

            for (i, &count) in counts.iter().enumerate() {
                let ballot = Ballot { seq: SmallVec::from_slice(&perms[i]) };
                map.insert(ballot, count);
            }
        }
    }
}

fn random_sampling_strategy(storage: &mut BallotStorage, nc: usize, ballot_size: usize, num_voters: usize) {
    match storage {
        BallotStorage::Dense(ballots, _) => {
            ballots.par_chunks_mut(ballot_size).for_each(|row| {
                let mut i = 0;
                let mut used = [false; 256];
                while i < ballot_size {
                    let j = fastrand::u8(0..nc as u8);
                    if !used[j as usize] {
                        row[i] = j;
                        used[j as usize] = true;
                        i += 1;
                    }
                }
            });
        },
        BallotStorage::Sparse(ref mut map, _) => {
            for _ in 0..num_voters {
                let mut ballot = SmallVec::with_capacity(ballot_size);
                let mut used = [false; 256];
                while ballot.len() < ballot_size {
                    let j = fastrand::u8(0..nc as u8);
                    if !used[j as usize] {
                        ballot.push(j);
                        used[j as usize] = true;
                    }
                }
                let ballot = Ballot { seq: ballot };
                *map.entry(ballot).or_insert(0) += 1;
            }
        }
    }
}

fn generate_ballots(nc: usize, ballot_size: usize, num_voters: usize) -> BallotStorage {
    let perm_cnt = partial_perm_count(nc, ballot_size);
    let mut storage = BallotStorage::new(perm_cnt, num_voters, ballot_size);

    match &storage {
        BallotStorage::Dense(_, _) => println!("[Using dense storage, {} ballots, {} permutations]", num_voters, perm_cnt),
        BallotStorage::Sparse(_, _) => println!("[Using sparse storage, {} ballots, {} permutations]", num_voters, perm_cnt),
    }

    if perm_cnt < 100_000_000 {
        println!("[Using precomputed partial permutation strategy]");
        partial_permutations_strategy(&mut storage, nc, ballot_size, num_voters);
    } else if nc < 30 || (nc as f64) * (nc as f64 - 1.0) / (ballot_size * 2) as f64 > ballot_size as f64 * 1.5 {
        println!("[Using random sampling strategy]");
        random_sampling_strategy(&mut storage, nc, ballot_size, num_voters);
    } else {
        println!("[Using partial shuffle strategy]");
        panic!("Partial shuffle strategy not implemented in this function");
    }
    storage
}

impl Election {
    fn new(candidates: Vec<String>, ballot_size: usize, num_voters: usize) -> Self {
        assert!(candidates.len() <= 256, "u8 candidate IDs require <= 256 candidates");

        let nc = candidates.len();
        let time = std::time::Instant::now();
        
        println!("Generating {} ballots", num_voters);
        let storage = generate_ballots(nc, ballot_size, num_voters);
        println!("Ballots generated in {:.2?}", time.elapsed());

        let ballot_count = match &storage {
            BallotStorage::Dense(_, ranks) => ranks.len(),
            BallotStorage::Sparse(_, ranks) => ranks.len(),
        };

        Self {
            candidates,
            ballot_size,
            num_voters,
            ballot_count,
            storage,
            active: vec![true; nc],
        }
    }

    #[inline]
    fn ballot_entry(&self, voter: usize, rank: u8) -> u8 {
        match &self.storage {
            BallotStorage::Dense(ballots, _) => {
                ballots[voter * self.ballot_size + rank as usize]
            },
            BallotStorage::Sparse(map, _voter_ranks) => {
                let (ballot, _idx) = map.iter().nth(voter).unwrap();
                ballot.seq[rank as usize]
            }
        }
    }

    #[inline]
    fn set_current_rank(&mut self, voter: usize, rank: u8) {
        match &mut self.storage {
            BallotStorage::Dense(_ballots, voter_ranks) => {
                voter_ranks[voter] = rank;
            },
            BallotStorage::Sparse(_map, voter_ranks) => {
                voter_ranks[voter] = rank;
            }
        }
    }

    #[inline]
    fn get_current_rank(&self, voter: usize) -> u8 {
        match &self.storage {
            BallotStorage::Dense(_ballots, voter_ranks) => {
                voter_ranks[voter]
            },
            BallotStorage::Sparse(_map, voter_ranks) => {
                voter_ranks[voter]
            }
        }
    }

    #[inline]
    fn get_voter_count(&self, voters: &[usize]) -> usize {
        match &self.storage {
            BallotStorage::Dense(_, _) => voters.len(),
            BallotStorage::Sparse(map, _) => {
                voters.iter().map(|&v| {
                    let (_ballot, count) = map.iter().nth(v).unwrap();
                    *count
                }).sum()
            }
        }
    }

    fn run(&mut self) -> Option<Winner> {
        let nc = self.candidates.len();

        println!("Starting election with {} candidates and {} voters", nc, self.num_voters);
        let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); nc];
        let time = std::time::Instant::now();

        let local_buckets = (0..self.ballot_count).into_par_iter().chunks(500_000).map(|chunk| {
            let mut local = vec![Vec::new(); nc];
            for v in chunk {
                local[self.ballot_entry(v, 0) as usize].push(v);
            }
            local
        }).collect::<Vec<_>>();

        println!("Chunks processed in {:.2?}", time.elapsed());
        let time = std::time::Instant::now();

        for thread_bucket in local_buckets {
            for (cand, voters) in thread_bucket.into_iter().enumerate() {
                buckets[cand].extend(voters);
            }
        }
        println!("Merged buckets in {:.2?}", time.elapsed());

        loop {
            let (min_cand, min_ct) = buckets.iter().enumerate()
                .filter(|(c, _)| self.active[*c])
                .map(|(c, b)| (c, self.get_voter_count(b)))
                .min_by_key(|&(_, b)| b)
                .unwrap();

            let (max_cand, max_ct) = buckets.iter().enumerate()
                .filter(|(c, _)| self.active[*c])
                .map(|(c, b)| (c, self.get_voter_count(b)))
                .max_by_key(|&(_, b)| b)
                .unwrap();

            println!(
                "{}@{}({:.2}%), {}@{}({:.2}%), voters left: {}",
                self.candidates[min_cand], min_ct, min_ct as f64 / self.num_voters as f64 * 100.0,
                self.candidates[max_cand], max_ct, max_ct as f64 / self.num_voters as f64 * 100.0,
                self.active_count()
            );

            if max_ct > self.num_voters / 2 || self.active_count() == 2 {
                let winner_idx = max_cand;
                return Some(Winner {
                    name: self.candidates[winner_idx].clone(),
                    votes: self.get_voter_count(&buckets[winner_idx])
                });
            }

            self.active[min_cand] = false;
            let eliminated = std::mem::take(&mut buckets[min_cand]);
            println!("Eliminated {}", self.candidates[min_cand]);

            let time = std::time::Instant::now();

            println!("Redistributing {} voters", eliminated.len());
            let local_buckets = eliminated.par_chunks(1_000_000).map(|chunk| {
                let mut local = vec![Vec::new(); nc].into_iter().map(|mut v| { v.reserve(chunk.len() / nc + 4); v}).collect::<Vec<_>>();
                for &v in chunk {
                    if let Some((next_cand, rank)) = self.advance_to_next_live_choice(v) {
                        local[next_cand as usize].push((v, rank));
                    }
                }
                local
            }).collect::<Vec<_>>();

            println!("Chunks processed in {:.2?}", time.elapsed());
            let time = std::time::Instant::now();

            for thread_bucket in local_buckets {
                for (cand, voters) in thread_bucket.into_iter().enumerate() {
                    buckets[cand].extend(voters.iter().map(|(v, rank)| { self.set_current_rank(*v, *rank); v}));
                }
            }
            println!("Redistributed in {:.2?}", time.elapsed());
        }
    }

    #[inline]
    fn active_count(&self) -> usize {
        self.active.iter().filter(|&&a| a).count()
    }

    #[inline]
    fn advance_to_next_live_choice(&self, voter: usize) -> Option<(u8, u8)> {
        let mut r = self.get_current_rank(voter) as usize;
        while r < self.ballot_size {
            let cand = self.ballot_entry(voter, r as u8);
            if self.active[cand as usize] {
                // self.current_rank[voter] = r as u8;
                return Some((cand, r as u8));
            }
            r += 1;
        }
        None
    }
}

fn partial_perm_count(nc: usize, k: usize) -> usize {
    if k > nc {
        return 0;
    }
    (0..k).fold(1, |acc, i| acc.saturating_mul(nc - i))
}

fn generate_partial_permutations(nc: usize, k: usize) -> Vec<Vec<u8>> {
    let mut results = Vec::new();
    let mut current = Vec::with_capacity(k);
    let mut used = vec![false; nc];

    fn backtrack(
        nc: usize, k: usize,
        current: &mut Vec<u8>, used: &mut [bool],
        results: &mut Vec<Vec<u8>>
    ) {
        if current.len() == k {
            results.push(current.clone());
            return;
        }
        for i in 0..nc {
            if !used[i] {
                used[i] = true;
                current.push(i as u8);
                backtrack(nc, k, current, used, results);
                current.pop();
                used[i] = false;
            }
        }
    }

    backtrack(nc, k, &mut current, &mut used, &mut results);
    results
}

fn prompt<T: std::str::FromStr + Ord + Copy>(msg: &str, default: T, min: T, max: T) -> T {
    let mut input = String::new();
    print!("{}", msg);
    io::stdout().flush().unwrap();
    io::stdin().read_line(&mut input).unwrap();

    input.trim().parse::<T>()
        .ok()
        .unwrap_or(default)
        .max(min)
        .min(max)
}

fn main() {
    // Read names from file
    let mut names = std::fs::read_to_string("names.txt")
        .expect("Failed to read names.txt")
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(String::from)
        .collect::<Vec<_>>();

    let candidate_count = prompt("Enter candidate count (max 256, default 7): ", 7, 2, 256);
    let ballot_size = prompt(&format!("Enter ballot size (max {}, default 5): ", candidate_count),
                             5, 1, candidate_count);
    let num_voters = prompt("Input voter count (default 1,000,000): ", 1_000_000, 1, usize::MAX);

    fastrand::shuffle(&mut names);
    let candidates = names.into_iter().take(candidate_count).collect::<Vec<_>>();

    let mut election = Election::new(candidates, ballot_size, num_voters);

    println!("Running election...");
    let time = std::time::Instant::now();
    
    if let Some(winner) = election.run() {
        println!(
            "Winner: {}, Votes: {}, {:.2}%, Total Time: {:.2?}",
            winner.name,
            winner.votes,
            winner.votes as f64 / election.num_voters as f64 * 100.0,
            time.elapsed()
        );
    } else {
        println!("No winner (unexpected).");
    }
}
