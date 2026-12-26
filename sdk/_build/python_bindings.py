# Copyright 2026 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Resolve component Python names without executing component code."""

import ast
from collections import defaultdict


class PythonBindings:
    """Identify a binding by its declaring scope and name, independent of traversal order."""

    def __init__(self, tree: ast.Module) -> None:
        """Collect scope declarations, argument annotations and method receivers in one pass."""
        self.root = tree
        self._scope = tree
        self._owners = {}
        self._parents = {}
        self._local = defaultdict(set)
        self._outer = defaultdict(set)
        self._global = defaultdict(set)
        self.annotations = {}
        self.fields = {}
        self.receivers = defaultdict(list)
        self.super_calls = {}
        self._visit(tree)

    def key(self, node: ast.AST, name: str) -> tuple[ast.AST, str]:
        """Resolve free names after collecting all locals, including later assignments."""
        scope = self._owners[node]
        while scope is not self.root:
            if name in self._global[scope]:
                break
            if name in self._local[scope] and name not in self._outer[scope]:
                return scope, name
            scope = self._parents[scope]
        return self.root, name

    def _visit(self, node):
        handler = self._HANDLERS.get(type(node))
        if handler:
            handler(self, node)
        else:
            self._children(node)

    def _children(self, node):
        for child in ast.iter_child_nodes(node):
            self._visit(child)

    def _declare(self, node, name):
        self._owners[node] = self._scope
        self._local[self._scope].add(name)

    def _enter(self, node):
        # Methods and nested classes do not capture the class namespace.
        previous = self._scope
        self._parents[node] = self._parents[previous] if isinstance(previous, ast.ClassDef) else previous
        self._scope = node
        return previous

    def _name(self, node):
        self._owners[node] = self._scope
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            self._local[self._scope].add(node.id)

    def _global_names(self, node):
        self._global[self._scope].update(node.names)

    def _nonlocal_names(self, node):
        self._outer[self._scope].update(node.names)

    def _imports(self, node):
        for item in node.names:
            self._declare(item, item.asname or item.name.partition(".")[0])

    def _handler(self, node):
        if node.name:
            self._declare(node, node.name)
        self._children(node)

    def _class_body(self, node):
        self._declare(node, node.name)
        for expr in (*node.decorator_list, *node.bases, *node.keywords):
            self._visit(expr)
        previous = self._enter(node)
        for statement in node.body:
            self._visit(statement)
        self._scope = previous

    def _function(self, node):
        """Bind the function outside its body and record actual instance and class receivers."""
        self._declare(node, node.name)
        for expr in node.decorator_list:
            self._visit(expr)
        if node.returns:
            self._visit(node.returns)
        args = node.args.posonlyargs + node.args.args
        if isinstance(self._scope, ast.ClassDef) and args and not any(
                getattr(d, "id", None) == "staticmethod" for d in node.decorator_list):
            self.receivers[self._scope].append(args[0])
        self._visit_body(node, node.body)

    def _annotation(self, annotation):
        if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
            annotation = ast.parse(annotation.value, mode="eval").body
        self._visit(annotation)
        return annotation

    def _annotated_assignment(self, node):
        self._visit(node.target)
        self.fields[node] = self._annotation(node.annotation)
        if node.value:
            self._visit(node.value)

    def _lambda_body(self, node):
        self._visit_body(node, [node.body])

    def _visit_body(self, node, body):
        """Resolve defaults and annotations in the defining scope and parameters in the body."""
        args = node.args
        for value in args.defaults + args.kw_defaults:
            if value:
                self._visit(value)
        parameters = [a for a in (*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg) if a]
        for arg in parameters:
            if arg.annotation:
                self.annotations[arg] = self._annotation(arg.annotation)
        previous = self._enter(node)
        for arg in parameters:
            self._declare(arg, arg.arg)
        for statement in body:
            self._visit(statement)
        self._scope = previous

    def _call(self, node):
        inside_function = isinstance(self._scope, (ast.FunctionDef, ast.AsyncFunctionDef))
        if inside_function and getattr(node.func, "id", None) == "super":
            args = self._scope.args.posonlyargs + self._scope.args.args
            if args:
                self.super_calls[node] = args[0]
        self._children(node)

    def _walrus(self, node):
        self._visit(node.value)
        # A walrus target inside a comprehension belongs to the containing code block.
        previous = self._scope
        while isinstance(self._scope, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            self._scope = self._parents[self._scope]
        self._visit(node.target)
        self._scope = previous

    def _comprehension(self, node):
        """Only the first iterable belongs to the enclosing scope."""
        self._visit(node.generators[0].iter)
        previous = self._enter(node)
        for position, generator in enumerate(node.generators):
            if position:
                self._visit(generator.iter)
            self._visit(generator.target)
            for condition in generator.ifs:
                self._visit(condition)
        if isinstance(node, ast.DictComp):
            self._visit(node.key)
            self._visit(node.value)
        else:
            self._visit(node.elt)
        self._scope = previous

    _HANDLERS = {
        ast.Name: _name,
        ast.Global: _global_names,
        ast.Nonlocal: _nonlocal_names,
        ast.Import: _imports,
        ast.ImportFrom: _imports,
        ast.ExceptHandler: _handler,
        ast.ClassDef: _class_body,
        ast.FunctionDef: _function,
        ast.AsyncFunctionDef: _function,
        ast.Lambda: _lambda_body,
        ast.AnnAssign: _annotated_assignment,
        ast.Call: _call,
        ast.NamedExpr: _walrus,
        ast.ListComp: _comprehension,
        ast.SetComp: _comprehension,
        ast.DictComp: _comprehension,
        ast.GeneratorExp: _comprehension,
    }
