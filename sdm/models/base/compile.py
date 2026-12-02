# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dynamic shapes of a compiled :meth:`~sdm.models.ICLModel.predict`."""

from __future__ import annotations

import weakref
from collections.abc import Callable, Sequence
from functools import partial
from typing import TYPE_CHECKING, Any, NamedTuple

import torch
from torch import Tensor

import sdm.processing as sp
from sdm import EnsembleTable, Stype, TableTensor
from sdm.processing.base import TensorOp
from sdm.processing.common.sequential import _chain_tensor_ops
from sdm.tensor.var_len import _mark_dynamic

if TYPE_CHECKING:
    from sdm.models.base.icl import ICLModel


def compile_predict(
    model: ICLModel,
    dynamic_dims: tuple[int, ...] | None = None,
    **kwargs: Any,
) -> Callable[..., TableTensor]:
    r"""Compile ``model.predict`` using :func:`torch.compile`.

    One graph serves queries and fits of any size along the dynamic
    dimensions, with any lists of categories, except that a size of zero or
    one compiles a graph of its own, *e.g.*, for a categorical column that
    holds a single category or only missing values in the query or in the
    context. Queries that declare the categories of the context, *e.g.*, a
    pandas ``Categorical`` with fixed categories, avoid it. With dynamic
    dimensions, a query without rows is predicted without the graph.

    Args:
        model: The model.
        dynamic_dims: The dimensions of the query to mark as dynamic
            instead of the default of ``model``, *e.g.*, ``(-2,)`` for the
            rows. The tensors that ``fit`` saved follow the query: with
            ``-2``, the context rows are dynamic as well. ``()`` marks none:
            the shapes are static, and every new shape compiles another
            graph. A dimension that the model cannot keep dynamic fails to
            compile.
        **kwargs: Keyword arguments passed to :func:`torch.compile`.
            ``dynamic`` defaults to ``False``, so that only the marked
            dimensions are dynamic. ``isolate_recompiles`` defaults to
            ``True``, since all models would otherwise share one recompile
            limit.
    """
    kwargs = {"dynamic": False, "isolate_recompiles": True} | kwargs
    compiled = torch.compile(model.predict, **kwargs)
    if dynamic_dims is None:
        dynamic_dims = model._default_dynamic_dims()
    # Without dynamic dimensions, none of the steps below are needed.
    if not dynamic_dims:
        return compiled
    for patch in model._dynamic_compile_patches():
        compiled = patch(compiled)

    def predict(
        x: Tensor | TableTensor,  # [..., R, D]
        *args: Any,
        **kwargs: Any,
    ) -> TableTensor:
        rows = x.size(-2)
        cache = model._cache
        if rows == 0 or cache is None:
            return model.predict(x, *args, **kwargs)
        # Counted from the last dimension, *e.g.*, `{-2}` for the rows, as the
        # tensors that `fit` saved declare theirs.
        dims = {dim % x.dim() - x.dim() for dim in dynamic_dims}
        # A graph specializes on sizes of zero and one, so a single row is
        # repeated if the rows are dynamic, unless callbacks see the rows.
        # Without a copy, queries that are different slices of one table, such
        # as `table[40:]` and `table[41:44]`, recompile or fail to compile.
        repeat = rows == 1 and -2 in dims and not kwargs.get("callbacks")
        x = x.clone(memory_format=torch.contiguous_format)
        if repeat:
            x = torch.cat([x, x], dim=-2)
        _mark_query(x, dims)
        cache._mark_dynamic(dims)
        out = compiled(x, *args, **kwargs)
        return out[..., :1, :] if repeat else out

    return predict


def _mark_query(x: Tensor, dims: set[int]) -> None:
    for dim in dims:
        dim %= x.dim()
        if isinstance(x, TableTensor):
            x._mark_dynamic(dim)
        else:
            torch._dynamo.mark_dynamic(x, dim)
    if isinstance(x, TableTensor):
        # Like the fitted lists of categories, the lists of the query follow
        # its data.
        for categories in x.categorical.categories:
            _mark_dynamic(categories, 0)


def compile_component(
    fn: Callable[..., Any],
    **kwargs: Any,
) -> Callable[..., Any]:
    r"""Compile a component of predict using :func:`torch.compile`.

    A component is a function that does the work on tensors, *e.g.*, the
    model of one estimator batch. :meth:`~sdm.models.ICLModel._predict` takes
    components in place of its default steps and runs the steps that organize
    the work as plain Python: validation, the loop over estimator batches,
    the prefetch of the fitted cache and the stacking of estimators.

    A graph of a component specializes on the Python values among its inputs,
    *e.g.*, names of columns, and on sizes of zero and one. Keep both outside
    of components to reuse their graphs after fits on other data.

    Args:
        fn: The component.
        kwargs: Keyword arguments passed to :func:`torch.compile`.
            ``dynamic`` defaults to ``False``, so that only the sizes that
            are marked, *e.g.*, by :func:`torch._dynamo.maybe_mark_dynamic`,
            are dynamic; with ``True``, all sizes are. ``isolate_recompiles``
            defaults to ``True``, since compiled calls of one function,
            *e.g.*, of the models of two tasks, would otherwise share one
            recompile limit.
    """
    kwargs = {"dynamic": False, "isolate_recompiles": True} | kwargs
    # A copy, from which `torch.compile` removes some options.
    if kwargs.get("options") is not None:
        kwargs["options"] = dict(kwargs["options"])
    # Sizes that are equal in the first call would otherwise share one symbol,
    # and compile another graph once they differ.
    return torch.fx.experimental._config.patch(use_duck_shape=False)(
        torch.compile(fn, **kwargs)
    )


def compile_features(**kwargs: Any) -> Callable[..., EnsembleTable]:
    r"""Compile the tensor ops of fitted feature processors.

    The returned function is called with the fitted feature processors of a
    recipe and a query, and transforms the query like their
    ``transform_ensemble``, see
    :meth:`~sdm.processing.execution.RecipeExecution.transform`. The tensor
    ops of the processors, see
    :meth:`~sdm.processing.EnsembleProcessor._member_tensor_ops`, run
    compiled, once per stype route and once for the processors after the
    routes, on the numerical block of each member, the tensor of its
    numerical columns, see :attr:`~sdm.TableTensor.blocks`. The names of
    columns and the processors without tensor ops, *e.g.*, the lookup of
    categories, stay plain Python, so that the graphs serve fits on other
    tables. Columns without a route pass through the dispatch, and the
    processors after it transform them as tables.

    A route whose blocks have less than two columns, on which a graph would
    specialize, runs uncompiled, and so do feature processors other than
    ``[..., StypeDispatch(...), ...]`` with tensor ops after the dispatch.

    Args:
        kwargs: Keyword arguments passed to :func:`compile_component`.
            ``dynamic`` defaults to ``True``, as every size of the blocks and
            of the fitted tensors follows the data. ``recompile_limit``
            defaults to 32, as each list of ops, *e.g.*, of a route, has its
            own graph.

    Returns:
        The function, to pass as ``features`` to
        :meth:`~sdm.models.ICLModel._predict`.
    """
    kwargs = {"dynamic": True, "recompile_limit": 32} | kwargs
    return partial(
        _transform_features, compile_component(_apply_ops, **kwargs)
    )


class _Route(NamedTuple):
    """An stype route: ``head`` transforms tables, then ``ops`` blocks."""

    stype: Stype
    head: tuple[sp.EnsembleProcessor, ...]
    #: The columns and the locations of the members after ``head``.
    layout: tuple[Any, ...]
    ops: tuple[tuple[TensorOp, ...], ...]  # per member
    #: Whether the blocks of all members have at least two columns before and
    #: after ``ops``.
    compiled: bool


class _FeaturePlan(NamedTuple):
    """Fitted feature processors as table processors and tensor ops.

    ``head`` transforms tables before the stype ``dispatch``, and ``ops`` the
    concatenated blocks of the ``routes``, whose columns become ``columns``.
    ``tail``, the processors after the dispatch, transforms the columns
    without a route.
    """

    #: The columns of the query that the plan was made for.
    query_columns: tuple[tuple[tuple[Stype, tuple[str, ...]], ...], ...]
    head: tuple[sp.EnsembleProcessor, ...]
    dispatch: sp.StypeDispatch
    routes: tuple[_Route, ...]
    tail: tuple[sp.EnsembleProcessor, ...]
    ops: tuple[tuple[TensorOp, ...], ...]  # per member
    columns: tuple[tuple[str, ...], ...]  # per member


# The plan of fitted feature processors, `None` if they are not supported.
_plans: weakref.WeakKeyDictionary[sp.EnsembleProcessor, _FeaturePlan | None]
_plans = weakref.WeakKeyDictionary()


def _transform_features(
    apply_ops: Callable[..., list[Tensor]],
    processor: sp.EnsembleProcessor,
    ensemble_table: EnsembleTable,
) -> EnsembleTable:
    # A plan is made for the columns of a query. Processors that are not
    # supported stay so.
    plan = _plans.get(processor)
    if processor not in _plans or (
        plan is not None and plan.query_columns != _columns(ensemble_table)
    ):
        plan = _plans[processor] = _feature_plan(processor, ensemble_table)
    if plan is None:
        return processor.transform_ensemble(ensemble_table)

    for child in plan.head:
        ensemble_table = child.transform_ensemble(ensemble_table)
    outs = []
    for route in plan.routes:
        table = ensemble_table.select_stypes(route.stype)
        for child in route.head:
            table = child.transform_ensemble(table)
        # The names of columns come from the plan, not from this table.
        assert _layout(table) == route.layout
        groups = [group.numerical for group in table._iter_groups()]
        # Copies, as a graph specializes on views, strides and inference
        # tensors, which the blocks of the query may be.
        blocks = [
            groups[group_id][position : position + 1].clone(
                memory_format=torch.contiguous_format
            )
            for group_id, position in table._locations
        ]
        apply = apply_ops if route.compiled else _apply_ops
        outs.append(apply(blocks, route.ops))
    blocks = apply_ops(
        [torch.cat(member, dim=-1) for member in zip(*outs, strict=True)],
        plan.ops,
    )
    # Columns without a route pass through the dispatch. The processors
    # after it transform them as a table without numerical columns, to which
    # the blocks are added.
    remainder = plan.dispatch._remainder_ensemble(ensemble_table)
    for child in plan.tail:
        remainder = child.transform_ensemble(remainder)
    tables = []
    for member_id, (columns, block) in enumerate(
        zip(plan.columns, blocks, strict=True)
    ):
        table = remainder[member_id]
        tables.append(
            TableTensor(
                columns=dict(table.column_groups) | {Stype.numerical: columns},
                **dict(TableTensor.items(table)) | {Stype.numerical: block[0]},
            )
        )
    return EnsembleTable.from_tables(
        tables=tables,
        member_table_ids=range(len(tables)),
    )


def _apply_ops(
    blocks: Sequence[Tensor],  # per member [1, ..., R, C]
    ops: Sequence[Sequence[TensorOp]],  # per member
) -> list[Tensor]:  # per member [1, ..., R, C]
    outs = []
    for x, member_ops in zip(blocks, ops, strict=True):
        # TODO: Split the rows, as the transforms of `RankGaussian` and
        # `ClipSigma` do, to bound the memory of large queries.
        for fn, args in member_ops:
            x = fn(x, *args)
        outs.append(x)
    return outs


def _columns(
    ensemble_table: EnsembleTable,
) -> tuple[tuple[tuple[Stype, tuple[str, ...]], ...], ...]:
    return tuple(
        group.column_groups for group in ensemble_table._iter_groups()
    )


def _layout(ensemble_table: EnsembleTable) -> tuple[Any, ...]:
    return _columns(ensemble_table), ensemble_table._locations


def _feature_plan(
    processor: sp.EnsembleProcessor,
    ensemble_table: EnsembleTable,
) -> _FeaturePlan | None:
    # Supported: `Sequential(*head, StypeDispatch, *tail)`, whose dispatch
    # has a fitted route for the columns that it does not pass through, and
    # whose tail has tensor ops.
    children = list(processor) if isinstance(processor, sp.Sequential) else []
    dispatches = [
        child for child in children if isinstance(child, sp.StypeDispatch)
    ]
    if not dispatches:
        return None
    dispatch = dispatches[0]
    cut = children.index(dispatch)
    query_columns = _columns(ensemble_table)
    head = tuple(children[:cut])
    for child in head:
        ensemble_table = child.transform_ensemble(ensemble_table)
    active = dispatch._active_routes
    # Numerical columns that pass through would meet the ops of the tail.
    if active is None or any(
        str(stype) not in active
        and (str(stype) in dispatch.processors or stype == Stype.numerical)
        for group in ensemble_table._iter_groups()
        for stype in group.active_stypes
    ):
        return None

    routes = []
    columns: list[tuple[str, ...]] = [()] * len(ensemble_table)
    for stype in active:
        route = dispatch.processors[stype]
        rest = list(route) if isinstance(route, sp.Sequential) else [route]
        table = ensemble_table.select_stypes(stype)
        # The leading processors of a route transform tables until the table
        # is numerical and the rest of the route has tensor ops.
        route_head: list[sp.EnsembleProcessor] = []
        while True:
            in_columns = [
                table[i].numerical_columns for i in range(len(table))
            ]
            numerical = all(
                group.active_stypes <= {Stype.numerical}
                for group in table._iter_groups()
            )
            found = _member_ops(rest, in_columns) if numerical else None
            if found is not None:
                break
            if not rest:
                return None
            route_head.append(rest.pop(0))
            table = route_head[-1].transform_ensemble(table)
        ops, out_columns = found
        widths = [len(names) for names in (*in_columns, *out_columns)]
        routes.append(
            _Route(
                stype=Stype(stype),
                head=tuple(route_head),
                layout=_layout(table),
                ops=ops,
                compiled=min(widths) > 1,
            )
        )
        columns = [a + b for a, b in zip(columns, out_columns, strict=True)]

    tail = tuple(children[cut + 1 :])
    found = _member_ops(tail, columns)
    if found is None:
        return None
    return _FeaturePlan(
        query_columns=query_columns,
        head=head,
        dispatch=dispatch,
        routes=tuple(routes),
        tail=tail,
        ops=found[0],
        columns=found[1],
    )


def _member_ops(
    processors: Sequence[sp.EnsembleProcessor],
    columns: Sequence[tuple[str, ...]],  # per member
) -> (
    tuple[tuple[tuple[TensorOp, ...], ...], tuple[tuple[str, ...], ...]] | None
):
    # The tensor ops of `processors` in turn and their output columns, both
    # per member, or `None` if the processors of a member cannot run as
    # tensor ops. No ops keep a block unchanged.
    ops, out_columns = [], []
    for member_id, member_columns in enumerate(columns):
        found = _chain_tensor_ops(processors, member_id, member_columns)
        if found is None:
            return None
        ops.append(found[0])
        out_columns.append(found[1])
    return tuple(ops), tuple(out_columns)
