//! Port of src/DoubleFish.Core/Corrections/StabilizationKeypointOrder.cs.
//!
//! The BOF response ordering used before limiting each stabilization cell. The sort is not
//! stable, and which of several equal responses survive the limit decides the result, so the
//! steps are kept exactly as they are in the C#.

use super::parallax_detector::Keypoint;

/// The `limit` strongest candidates in the order of the reference sort; all of them, in their
/// given order, when there are no more than `limit`.
pub(crate) fn select(candidates: &mut [Keypoint], limit: i32) -> Vec<Keypoint> {
    let limit = limit as usize;
    if candidates.len() > limit {
        let budget = candidates.len() as i32;
        sort(candidates, budget);
        return candidates[..limit].to_vec();
    }

    candidates.to_vec()
}

fn sort(mut points: &mut [Keypoint], mut budget: i32) {
    const INSERTION_LIMIT: usize = 32;
    while points.len() > INSERTION_LIMIT {
        if budget <= 0 {
            heap_sort(points);
            return;
        }

        let (pivot_first, pivot_last) = partition(points);
        budget = (budget >> 1) + (budget >> 2);
        let (head, lower) = points.split_at_mut(pivot_last);
        let higher = &mut head[..pivot_first];
        if higher.len() < lower.len() {
            sort(higher, budget);
            points = lower;
        } else {
            sort(lower, budget);
            points = higher;
        }
    }

    for i in 1..points.len() {
        let item = points[i];
        let mut index = i;
        while index > 0 && points[index - 1].response < item.response {
            points[index] = points[index - 1];
            index -= 1;
        }

        points[index] = item;
    }
}

fn partition(points: &mut [Keypoint]) -> (usize, usize) {
    let mut first = points.len() / 2;
    let right = points.len() - 1;
    if right > 40 {
        let step = points.len() / 8;
        order_three(points, 0, step, 2 * step);
        order_three(points, first - step, first, first + step);
        order_three(points, right - 2 * step, right - step, right);
        order_three(points, step, first, right - step);
    } else {
        order_three(points, 0, first, right);
    }

    let mut last = first + 1;
    let pivot = points[first].response;
    while first > 0 && points[first - 1].response == pivot {
        first -= 1;
    }

    while last < points.len() && points[last].response == pivot {
        last += 1;
    }

    let mut high = first;
    let mut low = last;
    loop {
        while low < points.len() && points[low].response <= pivot {
            if points[low].response == pivot {
                points.swap(last, low);
                last += 1;
            }

            low += 1;
        }

        while high > 0 && points[high - 1].response >= pivot {
            if points[high - 1].response == pivot {
                first -= 1;
                points.swap(first, high - 1);
            }

            high -= 1;
        }

        if high == 0 && low == points.len() {
            return (first, last);
        }

        if high == 0 {
            if last != low {
                points.swap(first, last);
            }

            last += 1;
            points.swap(first, low);
            first += 1;
            low += 1;
        } else if low == points.len() {
            high -= 1;
            first -= 1;
            points.swap(high, first);
            last -= 1;
            points.swap(first, last);
        } else {
            high -= 1;
            points.swap(low, high);
            low += 1;
        }
    }
}

fn order_three(points: &mut [Keypoint], first: usize, middle: usize, last: usize) {
    if points[middle].response > points[first].response {
        points.swap(first, middle);
    }

    if points[last].response > points[middle].response {
        points.swap(middle, last);
        if points[middle].response > points[first].response {
            points.swap(first, middle);
        }
    }
}

fn heap_sort(points: &mut [Keypoint]) {
    for i in (0..points.len() / 2).rev() {
        let item = points[i];
        fill_heap_hole(points, i, item);
    }

    for end in (1..points.len()).rev() {
        let item = points[end];
        points[end] = points[0];
        fill_heap_hole(&mut points[..end], 0, item);
    }
}

fn fill_heap_hole(heap: &mut [Keypoint], top: usize, item: Keypoint) {
    let mut hole = top;
    // `(heap.Length - 1) / 2` in the C#, where the length is never 0.
    let last_parent = (heap.len() - 1) / 2;
    while hole < last_parent {
        let mut child = 2 * hole + 2;
        if heap[child - 1].response < heap[child].response {
            child -= 1;
        }

        heap[hole] = heap[child];
        hole = child;
    }

    if hole == last_parent && (heap.len() & 1) == 0 {
        heap[hole] = heap[heap.len() - 1];
        hole = heap.len() - 1;
    }

    while hole > top {
        let parent = (hole - 1) / 2;
        if heap[parent].response <= item.response {
            break;
        }

        heap[hole] = heap[parent];
        hole = parent;
    }

    heap[hole] = item;
}
