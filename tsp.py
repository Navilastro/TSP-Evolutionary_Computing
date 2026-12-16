import math
import os
import random

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

base_dir = os.path.dirname(os.path.abspath(__file__))
filename = os.path.join(base_dir, "berlin52.tsp")


def read_tsp_data(file_path):
  coords = []
  in_coord_section = False

  with open(file_path, "r") as f:
    for line in f:
      line = line.strip()
      if not line:
        continue
      if line == "EOF":
        break
      if line == "NODE_COORD_SECTION":
        in_coord_section = True
        continue
      if in_coord_section:
        parts = line.split()
        if len(parts) >= 3:
          coords.append((float(parts[1]), float(parts[2])))

  n = len(coords)
  matrix = [[0.0 for _ in range(n)] for _ in range(n)]
  for i in range(n):
    for j in range(n):
      if i != j:
        dx = coords[i][0] - coords[j][0]
        dy = coords[i][1] - coords[j][1]
        matrix[i][j] = math.sqrt(dx * dx + dy * dy)
  return coords, matrix


def calculate_distance(chromosome):
  total = 0.0
  n = len(chromosome)
  for i in range(n):
    city1 = chromosome[i]
    city2 = chromosome[(i + 1) % n]
    total += dist_matrix[city1][city2]
  return round(total, 4)


def calculate_fitness(chromosome):
  dist = calculate_distance(chromosome)
  return 1.0 / dist


def create_initial_population(pop_size, num_cities):
  population = []
  for _ in range(pop_size):
    chrom = list(range(num_cities))
    random.shuffle(chrom)
    population.append(chrom)
  return population


def rank_based_selection(population):
  sorted_pop = sorted(
      population, key=lambda c: calculate_distance(c), reverse=True
  )
  n = len(population)
  total_rank = n * (n + 1) / 2
  pick = random.uniform(0, total_rank)

  current = 0
  for i in range(n):
    rank = i + 1
    current += rank
    if current >= pick:
      return sorted_pop[i][:]
  return sorted_pop[-1][:]


def roulette_based_selection(population):
  fitness_list = [calculate_fitness(c) for c in population]
  total_fitness = sum(fitness_list)
  pick = random.uniform(0, total_fitness)

  current = 0
  for i in range(len(population)):
    current += fitness_list[i]
    if current >= pick:
      return population[i][:]
  return population[-1][:]


def cycle_crossover(parent1, parent2):
  size = len(parent1)
  child = [-1] * size

  cycle_indices = []
  idx = 0
  while idx not in cycle_indices:
    cycle_indices.append(idx)
    val = parent2[idx]
    idx = parent1.index(val)

  for i in cycle_indices:
    child[i] = parent1[i]

  for i in range(size):
    if child[i] == -1:
      child[i] = parent2[i]

  return child


def insert_mutation(chromosome):
  chrom = chromosome[:]
  i, j = random.sample(range(len(chrom)), 2)
  city = chrom.pop(j)
  chrom.insert(i, city)
  return chrom


def random_slide(chromosome):
  chrom = chromosome[:]
  n = len(chrom)
  i, j = sorted(random.sample(range(n), 2))

  segment = chrom[i : j + 1]
  remaining = chrom[:i] + chrom[j + 1 :]
  new_pos = random.randint(0, len(remaining))

  return remaining[:new_pos] + segment + remaining[new_pos:]


def two_opt(chromosome):
  best = chromosome[:]
  best_dist = calculate_distance(best)
  n = len(best)
  improved = True

  while improved:
    improved = False
    for i in range(1, n - 1):
      for j in range(i + 1, n):
        new_chrom = best[:i] + best[i : j + 1][::-1] + best[j + 1 :]
        new_dist = calculate_distance(new_chrom)
        if new_dist < best_dist:
          best = new_chrom
          best_dist = new_dist
          improved = True
  return best


def three_opt(chromosome):
  best = chromosome[:]
  best_dist = calculate_distance(best)
  n = len(best)

  for i in range(n - 4):
    for j in range(i + 2, n - 2):
      for k in range(j + 2, n):
        A = best[: i + 1]
        B = best[i + 1 : j + 1]
        C = best[j + 1 : k + 1]
        D = best[k + 1 :]

        candidates = [
            A + B[::-1] + C + D,
            A + B + C[::-1] + D,
            A + B[::-1] + C[::-1] + D,
            A + C + B + D,
            A + C[::-1] + B + D,
            A + C + B[::-1] + D,
            A + C[::-1] + B[::-1] + D,
        ]

        for candidate in candidates:
          d = calculate_distance(candidate)
          if d < best_dist:
            best = candidate
            best_dist = d
  return best


PAUSE_TIME = 0.1


def tour_xy(chromosome):
  closed = list(chromosome) + [chromosome[0]]
  xs = [coords[c][0] for c in closed]
  ys = [coords[c][1] for c in closed]
  return xs, ys


def setup_plot():
  plt.ion()
  fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
  fig.canvas.manager.set_window_title(
      f"GA for TSP - {os.path.basename(filename)}"
  )

  xs = [c[0] for c in coords]
  ys = [c[1] for c in coords]
  ax1.scatter(xs, ys, c="tab:red", s=25, zorder=3, label="Cities")
  (tour_line,) = ax1.plot([], [], "-", color="tab:blue", lw=1.5, zorder=2,
                          label="Best tour")
  ax1.set_xlabel("X")
  ax1.set_ylabel("Y")
  ax1.set_title("Best Tour")
  ax1.legend(loc="upper right", fontsize=8)

  (dist_line,) = ax2.plot([], [], "o-", color="tab:blue", markersize=3,
                          label="Best Distance")
  ax2.set_xlabel("Generation")
  ax2.set_ylabel("Best Distance", color="tab:blue")
  ax2.tick_params(axis="y", labelcolor="tab:blue")
  ax2.grid(True, alpha=0.3)
  ax2.xaxis.set_major_locator(MaxNLocator(integer=True))
  ax2.set_title("Generation Progress")

  ax2_fit = ax2.twinx()
  (fit_line,) = ax2_fit.plot([], [], "--", color="tab:green", lw=1.2,
                             label="Best Fitness")
  ax2_fit.set_ylabel("Best Fitness (1 / distance)", color="tab:green")
  ax2_fit.tick_params(axis="y", labelcolor="tab:green")
  ax2_fit.yaxis.get_major_formatter().get_offset = lambda: "Best"
  ax2.legend(handles=[dist_line, fit_line], loc="center right", fontsize=8)

  fig.tight_layout()
  return {
      "fig": fig, "ax1": ax1, "ax2": ax2, "ax2_fit": ax2_fit,
      "tour_line": tour_line,
      "dist_line": dist_line, "fit_line": fit_line,
      "gens": [], "dists": [], "fits": [],
  }


def draw_tour(viz, chromosome, title):
  xs, ys = tour_xy(chromosome)
  viz["tour_line"].set_data(xs, ys)
  viz["ax1"].set_title(title)


def refresh(viz, pause=PAUSE_TIME):
  if not plt.fignum_exists(viz["fig"].number):
    return
  viz["fig"].canvas.draw_idle()
  plt.pause(pause)


def update_plot(viz, gen, chromosome, distance):
  draw_tour(viz, chromosome,
            f"Generation {gen} | Best Distance: {distance:.2f}")

  viz["gens"].append(gen)
  viz["dists"].append(distance)
  viz["fits"].append(1.0 / distance)
  viz["dist_line"].set_data(viz["gens"], viz["dists"])
  viz["fit_line"].set_data(viz["gens"], viz["fits"])
  for ax in (viz["ax2"], viz["ax2_fit"]):
    ax.relim()
    ax.autoscale_view()
  viz["ax2"].set_xlim(0.5, max(viz["gens"][-1], 2) + 0.5)
  viz["ax2"].set_title(
      f"Generation Progress (Unchanged: {unchanged_counter})"
  )
  refresh(viz)


def show_final_comparison(viz, opt2, opt3):
  d2 = calculate_distance(opt2)
  d3 = calculate_distance(opt3)
  final_chrom, final_name, final_d = (
      (opt2, "2-Opt", d2) if d2 <= d3 else (opt3, "3-Opt", d3)
  )

  draw_tour(viz, final_chrom,
            f"FINAL ({final_name}) | Distance: {final_d:.2f}")
  viz["tour_line"].set_color("tab:purple")
  viz["tour_line"].set_label(f"{final_name} ({final_d:.2f})")
  viz["ax1"].legend(loc="upper right", fontsize=8)

  ax2 = viz["ax2"]
  h2 = ax2.axhline(d2, color="tab:orange", ls=":", lw=1.5,
                   label=f"2-Opt ({d2:.2f})")
  h3 = ax2.axhline(d3, color="tab:purple", ls="-.", lw=1.5,
                   label=f"3-Opt ({d3:.2f})")
  ax2.relim()
  ax2.autoscale_view()
  ax2.set_title("Progress of Optimizations")
  ax2.legend(handles=[viz["dist_line"], viz["fit_line"], h2, h3],
             loc="center right", fontsize=8)
  refresh(viz, 0.5)


coords, dist_matrix = read_tsp_data(filename)
num_cities = len(dist_matrix)
pop_size = 100
print(f"Loaded {num_cities} cities from '{os.path.basename(filename)}'.\n")

population = create_initial_population(pop_size, num_cities)

best_solution = None
best_distance = 999999999.0
unchanged_counter = 0

viz = setup_plot()

print("Starting Genetic Algorithm...\n")

for gen in range(1, 101):
  population.sort(key=lambda c: calculate_distance(c))
  current_best = population[0][:]
  current_dist = calculate_distance(current_best)

  if current_dist < best_distance:
    best_distance = current_dist
    best_solution = current_best[:]
    unchanged_counter = 0
  else:
    unchanged_counter += 1

  best_fitness = 1.0 / best_distance
  print(
      f"Generation {gen} -> Best Distance: {best_distance:.2f} | Best Fitness:"
      f" {best_fitness:.6f} | Unchanged: {unchanged_counter}"
  )

  update_plot(viz, gen, best_solution, best_distance)

  if unchanged_counter == 5:
    print(
        "\nTermination Criterion: The best solution has not changed for 5"
        " consecutive iterations."
    )
    break

  if gen == 100:
    print("\nTermination Criterion: Reached 100 generations.")
    break

  next_population = []
  next_population.append(best_solution[:])

  for i in range(99):
    if random.random() < 0.5:
      p1 = rank_based_selection(population)
      p2 = rank_based_selection(population)
    else:
      p1 = roulette_based_selection(population)
      p2 = roulette_based_selection(population)

    child = cycle_crossover(p1, p2)

    if i % 2 == 0:
      child = insert_mutation(child)
    else:
      child = random_slide(child)

    next_population.append(child)

  population = next_population

print("\n\tFINAL RESULTS:")
print("Best Chromosome:", best_solution)
print("Best Distance:", round(best_distance, 2))

opt2_chrom = two_opt(best_solution)
print("\n2-Opt Optimized Tour:", opt2_chrom)
print("2-Opt Optimized Distance:", round(calculate_distance(opt2_chrom), 2))
draw_tour(viz, opt2_chrom,
          f"2-Opt | Distance: {calculate_distance(opt2_chrom):.2f}")
refresh(viz, 1.0)

opt3_chrom = three_opt(best_solution)
print("\n3-Opt Optimized Tour:", opt3_chrom)
print("3-Opt Optimized Distance:", round(calculate_distance(opt3_chrom), 2))
draw_tour(viz, opt3_chrom,
          f"3-Opt | Distance: {calculate_distance(opt3_chrom):.2f}")
refresh(viz, 1.0)

show_final_comparison(viz, opt2_chrom, opt3_chrom)
plt.ioff()
plt.show()
