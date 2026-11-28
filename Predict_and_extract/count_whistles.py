import csv


def _parse_row(row):
    """Parse (start_time, end_time) from a 2-column or 4-column predictions row."""
    for start_col in (1, 0):
        try:
            return float(row[start_col]), float(row[start_col + 1])
        except (ValueError, IndexError):
            continue
    raise ValueError(f"Could not parse interval from row: {row}")


def howmanywhistlesinthisfile(csv_file_path):
    """
    Counts the total number of whistle groups in a CSV file, applying the consecutive whistle grouping rules.

    Args:
        csv_file_path (str): The path to the CSV file.

    Returns:
        int: The total number of whistle groups. Returns -1 if there's an error.
    """
    try:
        with open(csv_file_path, 'r', newline='') as file:
            reader = csv.reader(file)
            next(reader, None)  # Safely skip header row if it exists

            intervals = []
            for row in reader:
                try:
                    intervals.append(_parse_row(row))
                except ValueError as e:
                    print(f"Warning: Skipping row due to error: {e} - Row data: {row}")

            intervals.sort(key=lambda pair: pair[0])
            consecutive_whistles = []
            last_end_time = None
            total_whistle_groups = 0

            for start_time, end_time in intervals:
                if last_end_time is None or start_time <= last_end_time + 1e-9:
                    consecutive_whistles.append((start_time, end_time))
                    last_end_time = max(last_end_time, end_time) if last_end_time is not None else end_time
                else:
                    total_whistle_groups += count_whistle_groups(consecutive_whistles)
                    consecutive_whistles = [(start_time, end_time)]
                    last_end_time = end_time

            if consecutive_whistles:
                total_whistle_groups += count_whistle_groups(consecutive_whistles)
            return total_whistle_groups

    except FileNotFoundError:
        print(f"Error: File not found at {csv_file_path}")
        return -1
    except Exception as e:
        print(f"An error occurred: {e}")
        return -1


def count_whistle_groups(consecutive_whistles):
    """Counts groups of consecutive whistles based on the specified rules."""
    num_whistles = len(consecutive_whistles)
    if num_whistles <= 0:
        return 0
    return (num_whistles + 2) // 3


